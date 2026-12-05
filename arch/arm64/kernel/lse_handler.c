/*
 * ARMv8.1-A LSE (Large System Extensions) & ARMv8.2-A DotProd/FP16 Emulation
 * for ARMv8.0-A CPUs (Exynos 7904 / Cortex-A73 & Cortex-A53).
 *
 * Emulates EL0 instructions:
 *   - CAS / CASA / CASL / CASAL (8/16/32/64-bit)
 *   - CASP / CASPA / CASPL / CASPAL (32/64-bit pairs)
 *   - SWP / SWPA / SWPL / SWPAL (8/16/32/64-bit)
 *   - LDADD / LDCLR / LDEOR / LDSET / LDSMAX / LDSMIN / LDUMAX / LDUMIN
 *     (and ST* aliases when Rt == 31, 8/16/32/64-bit)
 *   - UDOT / SDOT (vector and indexed element)
 *   - FABS / FNEG (scalar H and vector .4H / .8H FP16 sign-bit ops)
 */

#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#include <linux/sched.h>
#include <linux/signal.h>
#include <linux/string.h>
#include <linux/uaccess.h>
#include <asm/fpsimd.h>
#include <asm/system_misc.h>
#include <asm/traps.h>
#include <asm/uaccess.h>

static void lse_send_sigsegv(struct pt_regs *regs, unsigned long raw_addr)
{
	siginfo_t info;
	unsigned long addr = untagged_addr(raw_addr);

	down_read(&current->mm->mmap_sem);
	info.si_code = find_vma(current->mm, addr) ? SEGV_ACCERR : SEGV_MAPERR;
	up_read(&current->mm->mmap_sem);

	info.si_signo = SIGSEGV;
	info.si_errno = 0;
	info.si_addr = (void __user *)raw_addr;

	arm64_notify_die("LSE emulation memory fault", regs, &info, 0);
}

static void lse_send_sigbus(struct pt_regs *regs, unsigned long raw_addr)
{
	siginfo_t info;

	memset(&info, 0, sizeof(info));
	info.si_signo = SIGBUS;
	info.si_errno = 0;
	info.si_code = BUS_ADRALN;
	info.si_addr = (void __user *)raw_addr;

	arm64_notify_die("LSE emulation alignment fault", regs, &info, 0);
}

static inline u64 lse_read_reg(struct pt_regs *regs, unsigned int r)
{
	return (r == 31) ? 0 : regs->regs[r];
}

static inline unsigned long lse_read_base(struct pt_regs *regs, unsigned int rn)
{
	return (rn == 31) ? regs->sp : regs->regs[rn];
}

static inline void lse_write_reg(struct pt_regs *regs, unsigned int r,
				 u64 val, unsigned int size)
{
	if (r == 31)
		return;
	if (size == 3)
		regs->regs[r] = val;
	else
		regs->regs[r] = (u32)val;
}

static inline u64 lse_mask_width(u64 val, unsigned int size)
{
	switch (size) {
	case 0:
		return (u8)val;
	case 1:
		return (u16)val;
	case 2:
		return (u32)val;
	default:
		return val;
	}
}

/*
 * Single-attempt CAS helper using ARMv8.0 load-acquire/store-release
 * exclusives. Uses earlyclobber ("=&r") on all outputs so Clang never
 * aliases status or loaded values with operand/address registers.
 */
#define __lse_cas_asm(sz_sfx, wpre, old, cmpval, newval, addr, res)	\
do {									\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	ldaxr" sz_sfx "	%" wpre "1, [%5]\n"			\
	"	cmp		%" wpre "1, %" wpre "2\n"		\
	"	b.ne		1f\n"					\
	"2:	stlxr" sz_sfx "	%w0, %" wpre "3, [%5]\n"		\
	"	cbz		%w0, 3f\n"				\
	"	mov		%w0, %w4\n"				\
	"	b		3f\n"					\
	"1:	clrex\n"						\
	"	mov		%w0, #0\n"				\
	"	b		3f\n"					\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"4:	mov		%w0, %w6\n"				\
	"	b		3f\n"					\
	"	.popsection\n"						\
	"3:\n"								\
	_ASM_EXTABLE(0b, 4b)						\
	_ASM_EXTABLE(2b, 4b)						\
	: "=&r" (res), "=&r" (old)					\
	: "r" (cmpval), "r" (newval), "i" (-EAGAIN),			\
	  "r" (addr), "i" (-EFAULT)					\
	: "cc", "memory");						\
	uaccess_disable();						\
} while (0)

static int lse_cas_handler(struct pt_regs *regs, u32 instr)
{
	unsigned int size = (instr >> 30) & 3;
	unsigned int rs = (instr >> 16) & 0x1f;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	unsigned long raw_addr = lse_read_base(regs, rn);
	unsigned long addr = untagged_addr(raw_addr);
	unsigned int bytes = 1U << size;
	u64 cmpval = lse_mask_width(lse_read_reg(regs, rs), size);
	u64 newval = lse_mask_width(lse_read_reg(regs, rt), size);
	u64 old = 0;
	int res;

	if (addr & (bytes - 1)) {
		lse_send_sigbus(regs, raw_addr);
		return 0;
	}
	if (!access_ok(VERIFY_WRITE, (void __user *)addr, bytes)) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	while (1) {
		switch (size) {
		case 0:
			__lse_cas_asm("b", "w", old, cmpval, newval, addr, res);
			break;
		case 1:
			__lse_cas_asm("h", "w", old, cmpval, newval, addr, res);
			break;
		case 2:
			__lse_cas_asm("", "w", old, cmpval, newval, addr, res);
			break;
		default:
			__lse_cas_asm("", "", old, cmpval, newval, addr, res);
			break;
		}

		if (res != -EAGAIN)
			break;
		if (signal_pending(current))
			return 0;
		cond_resched();
	}

	if (res < 0) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	lse_write_reg(regs, rs, old, size);
	regs->pc += 4;
	return 0;
}

#define __lse_casp_asm(wpre, old0, old1, cmp0, cmp1, new0, new1, addr, res) \
do {									\
	u64 __t0, __t1;							\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	ldaxp		%" wpre "1, %" wpre "2, [%9]\n"	\
	"	eor		%" wpre "3, %" wpre "1, %" wpre "5\n"	\
	"	eor		%" wpre "4, %" wpre "2, %" wpre "6\n"	\
	"	orr		%" wpre "3, %" wpre "3, %" wpre "4\n"	\
	"	cbnz		%" wpre "3, 1f\n"			\
	"2:	stlxp		%w0, %" wpre "7, %" wpre "8, [%9]\n"	\
	"	cbz		%w0, 3f\n"				\
	"	mov		%w0, %w10\n"				\
	"	b		3f\n"					\
	"1:	clrex\n"						\
	"	mov		%w0, #0\n"				\
	"	b		3f\n"					\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"4:	mov		%w0, %w11\n"				\
	"	b		3f\n"					\
	"	.popsection\n"						\
	"3:\n"								\
	_ASM_EXTABLE(0b, 4b)						\
	_ASM_EXTABLE(2b, 4b)						\
	: "=&r" (res), "=&r" (old0), "=&r" (old1),			\
	  "=&r" (__t0), "=&r" (__t1)					\
	: "r" (cmp0), "r" (cmp1), "r" (new0), "r" (new1),		\
	  "r" (addr), "i" (-EAGAIN), "i" (-EFAULT)			\
	: "memory");							\
	uaccess_disable();						\
} while (0)

static int lse_casp_handler(struct pt_regs *regs, u32 instr)
{
	unsigned int is64 = (instr >> 30) & 1;
	unsigned int rs = (instr >> 16) & 0x1f;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	unsigned long raw_addr, addr;
	unsigned int bytes = is64 ? 16U : 8U;
	unsigned int wsize = is64 ? 3 : 2;
	u64 cmp0, cmp1, new0, new1, old0 = 0, old1 = 0;
	int res;

	if ((rs & 1) || (rt & 1))
		return 1;

	raw_addr = lse_read_base(regs, rn);
	addr = untagged_addr(raw_addr);

	if (addr & (bytes - 1)) {
		lse_send_sigbus(regs, raw_addr);
		return 0;
	}
	if (!access_ok(VERIFY_WRITE, (void __user *)addr, bytes)) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	cmp0 = lse_mask_width(lse_read_reg(regs, rs), wsize);
	cmp1 = lse_mask_width(lse_read_reg(regs, rs + 1), wsize);
	new0 = lse_mask_width(lse_read_reg(regs, rt), wsize);
	new1 = lse_mask_width(lse_read_reg(regs, rt + 1), wsize);

	while (1) {
		if (is64)
			__lse_casp_asm("", old0, old1, cmp0, cmp1,
				       new0, new1, addr, res);
		else
			__lse_casp_asm("w", old0, old1, cmp0, cmp1,
				       new0, new1, addr, res);

		if (res != -EAGAIN)
			break;
		if (signal_pending(current))
			return 0;
		cond_resched();
	}

	if (res < 0) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	lse_write_reg(regs, rs, old0, wsize);
	lse_write_reg(regs, rs + 1, old1, wsize);
	regs->pc += 4;
	return 0;
}

#define __lse_swp_asm(sz_sfx, wpre, old, newval, addr, res)		\
do {									\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	ldaxr" sz_sfx "	%" wpre "1, [%4]\n"			\
	"1:	stlxr" sz_sfx "	%w0, %" wpre "2, [%4]\n"		\
	"	cbz		%w0, 2f\n"				\
	"	mov		%w0, %w3\n"				\
	"	b		2f\n"					\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"3:	mov		%w0, %w5\n"				\
	"	b		2f\n"					\
	"	.popsection\n"						\
	"2:\n"								\
	_ASM_EXTABLE(0b, 3b)						\
	_ASM_EXTABLE(1b, 3b)						\
	: "=&r" (res), "=&r" (old)					\
	: "r" (newval), "i" (-EAGAIN), "r" (addr), "i" (-EFAULT)	\
	: "memory");							\
	uaccess_disable();						\
} while (0)

static int lse_swp_handler(struct pt_regs *regs, u32 instr)
{
	unsigned int size = (instr >> 30) & 3;
	unsigned int rs = (instr >> 16) & 0x1f;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	unsigned long raw_addr = lse_read_base(regs, rn);
	unsigned long addr = untagged_addr(raw_addr);
	unsigned int bytes = 1U << size;
	u64 newval = lse_mask_width(lse_read_reg(regs, rs), size);
	u64 old = 0;
	int res;

	if (addr & (bytes - 1)) {
		lse_send_sigbus(regs, raw_addr);
		return 0;
	}
	if (!access_ok(VERIFY_WRITE, (void __user *)addr, bytes)) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	while (1) {
		switch (size) {
		case 0:
			__lse_swp_asm("b", "w", old, newval, addr, res);
			break;
		case 1:
			__lse_swp_asm("h", "w", old, newval, addr, res);
			break;
		case 2:
			__lse_swp_asm("", "w", old, newval, addr, res);
			break;
		default:
			__lse_swp_asm("", "", old, newval, addr, res);
			break;
		}

		if (res != -EAGAIN)
			break;
		if (signal_pending(current))
			return 0;
		cond_resched();
	}

	if (res < 0) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	lse_write_reg(regs, rt, old, size);
	regs->pc += 4;
	return 0;
}

/*
 * Atomic memory ALU operations between ldaxr* and stlxr* (pure register ops
 * so the exclusive monitor is never disturbed).
 */
#define __lse_ldop_asm(sz_sfx, wpre, alu_insn, old, op, addr, res)	\
do {									\
	u64 __new;							\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	ldaxr" sz_sfx "	%" wpre "1, [%5]\n"			\
	"	" alu_insn "\n"						\
	"1:	stlxr" sz_sfx "	%w0, %" wpre "2, [%5]\n"		\
	"	cbz		%w0, 2f\n"				\
	"	mov		%w0, %w4\n"				\
	"	b		2f\n"					\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"3:	mov		%w0, %w6\n"				\
	"	b		2f\n"					\
	"	.popsection\n"						\
	"2:\n"								\
	_ASM_EXTABLE(0b, 3b)						\
	_ASM_EXTABLE(1b, 3b)						\
	: "=&r" (res), "=&r" (old), "=&r" (__new)			\
	: "r" (op), "i" (-EAGAIN), "r" (addr), "i" (-EFAULT)		\
	: "cc", "memory");						\
	uaccess_disable();						\
} while (0)

#define __lse_ldminmax_asm(sz_sfx, wpre, sext_insn, cond, old, op, addr, res) \
do {									\
	u64 __new, __sa, __sb;						\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	ldaxr" sz_sfx "	%" wpre "1, [%7]\n"			\
	"	" sext_insn "\n"					\
	"	cmp		%" wpre "3, %" wpre "4\n"		\
	"	csel		%" wpre "2, %" wpre "1, %" wpre "5, " cond "\n" \
	"1:	stlxr" sz_sfx "	%w0, %" wpre "2, [%7]\n"		\
	"	cbz		%w0, 2f\n"				\
	"	mov		%w0, %w6\n"				\
	"	b		2f\n"					\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"3:	mov		%w0, %w8\n"				\
	"	b		2f\n"					\
	"	.popsection\n"						\
	"2:\n"								\
	_ASM_EXTABLE(0b, 3b)						\
	_ASM_EXTABLE(1b, 3b)						\
	: "=&r" (res), "=&r" (old), "=&r" (__new),			\
	  "=&r" (__sa), "=&r" (__sb)					\
	: "r" (op), "i" (-EAGAIN), "r" (addr), "i" (-EFAULT)		\
	: "cc", "memory");						\
	uaccess_disable();						\
} while (0)

static int lse_ldop_attempt(unsigned int size, unsigned int opc,
			    unsigned long addr, u64 op, u64 *oldp)
{
	u64 old = 0;
	int res = -EINVAL;

	switch (opc) {
	case 0: /* LDADD / STADD */
		switch (size) {
		case 0:
			__lse_ldop_asm("b", "w", "add %w2, %w1, %w3", old, op, addr, res);
			break;
		case 1:
			__lse_ldop_asm("h", "w", "add %w2, %w1, %w3", old, op, addr, res);
			break;
		case 2:
			__lse_ldop_asm("", "w", "add %w2, %w1, %w3", old, op, addr, res);
			break;
		case 3:
			__lse_ldop_asm("", "", "add %2, %1, %3", old, op, addr, res);
			break;
		}
		break;
	case 1: /* LDCLR / STCLR */
		switch (size) {
		case 0:
			__lse_ldop_asm("b", "w", "bic %w2, %w1, %w3", old, op, addr, res);
			break;
		case 1:
			__lse_ldop_asm("h", "w", "bic %w2, %w1, %w3", old, op, addr, res);
			break;
		case 2:
			__lse_ldop_asm("", "w", "bic %w2, %w1, %w3", old, op, addr, res);
			break;
		case 3:
			__lse_ldop_asm("", "", "bic %2, %1, %3", old, op, addr, res);
			break;
		}
		break;
	case 2: /* LDEOR / STEOR */
		switch (size) {
		case 0:
			__lse_ldop_asm("b", "w", "eor %w2, %w1, %w3", old, op, addr, res);
			break;
		case 1:
			__lse_ldop_asm("h", "w", "eor %w2, %w1, %w3", old, op, addr, res);
			break;
		case 2:
			__lse_ldop_asm("", "w", "eor %w2, %w1, %w3", old, op, addr, res);
			break;
		case 3:
			__lse_ldop_asm("", "", "eor %2, %1, %3", old, op, addr, res);
			break;
		}
		break;
	case 3: /* LDSET / STSET */
		switch (size) {
		case 0:
			__lse_ldop_asm("b", "w", "orr %w2, %w1, %w3", old, op, addr, res);
			break;
		case 1:
			__lse_ldop_asm("h", "w", "orr %w2, %w1, %w3", old, op, addr, res);
			break;
		case 2:
			__lse_ldop_asm("", "w", "orr %w2, %w1, %w3", old, op, addr, res);
			break;
		case 3:
			__lse_ldop_asm("", "", "orr %2, %1, %3", old, op, addr, res);
			break;
		}
		break;
	case 4: /* LDSMAX / STSMAX */
		switch (size) {
		case 0:
			__lse_ldminmax_asm("b", "w", "sxtb %w3, %w1; sxtb %w4, %w5",
					   "gt", old, op, addr, res);
			break;
		case 1:
			__lse_ldminmax_asm("h", "w", "sxth %w3, %w1; sxth %w4, %w5",
					   "gt", old, op, addr, res);
			break;
		case 2:
			__lse_ldminmax_asm("", "w", "mov %w3, %w1; mov %w4, %w5",
					   "gt", old, op, addr, res);
			break;
		case 3:
			__lse_ldminmax_asm("", "", "mov %3, %1; mov %4, %5",
					   "gt", old, op, addr, res);
			break;
		}
		break;
	case 5: /* LDSMIN / STSMIN */
		switch (size) {
		case 0:
			__lse_ldminmax_asm("b", "w", "sxtb %w3, %w1; sxtb %w4, %w5",
					   "lt", old, op, addr, res);
			break;
		case 1:
			__lse_ldminmax_asm("h", "w", "sxth %w3, %w1; sxth %w4, %w5",
					   "lt", old, op, addr, res);
			break;
		case 2:
			__lse_ldminmax_asm("", "w", "mov %w3, %w1; mov %w4, %w5",
					   "lt", old, op, addr, res);
			break;
		case 3:
			__lse_ldminmax_asm("", "", "mov %3, %1; mov %4, %5",
					   "lt", old, op, addr, res);
			break;
		}
		break;
	case 6: /* LDUMAX / STUMAX */
		switch (size) {
		case 0:
			__lse_ldminmax_asm("b", "w", "uxtb %w3, %w1; uxtb %w4, %w5",
					   "hi", old, op, addr, res);
			break;
		case 1:
			__lse_ldminmax_asm("h", "w", "uxth %w3, %w1; uxth %w4, %w5",
					   "hi", old, op, addr, res);
			break;
		case 2:
			__lse_ldminmax_asm("", "w", "mov %w3, %w1; mov %w4, %w5",
					   "hi", old, op, addr, res);
			break;
		case 3:
			__lse_ldminmax_asm("", "", "mov %3, %1; mov %4, %5",
					   "hi", old, op, addr, res);
			break;
		}
		break;
	case 7: /* LDUMIN / STUMIN */
		switch (size) {
		case 0:
			__lse_ldminmax_asm("b", "w", "uxtb %w3, %w1; uxtb %w4, %w5",
					   "lo", old, op, addr, res);
			break;
		case 1:
			__lse_ldminmax_asm("h", "w", "uxth %w3, %w1; uxth %w4, %w5",
					   "lo", old, op, addr, res);
			break;
		case 2:
			__lse_ldminmax_asm("", "w", "mov %w3, %w1; mov %w4, %w5",
					   "lo", old, op, addr, res);
			break;
		case 3:
			__lse_ldminmax_asm("", "", "mov %3, %1; mov %4, %5",
					   "lo", old, op, addr, res);
			break;
		}
		break;
	}

	*oldp = old;
	return res;
}

static int lse_ldop_handler(struct pt_regs *regs, u32 instr)
{
	unsigned int size = (instr >> 30) & 3;
	unsigned int rs = (instr >> 16) & 0x1f;
	unsigned int opc = (instr >> 12) & 7;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	unsigned long raw_addr = lse_read_base(regs, rn);
	unsigned long addr = untagged_addr(raw_addr);
	unsigned int bytes = 1U << size;
	u64 op = lse_mask_width(lse_read_reg(regs, rs), size);
	u64 old = 0;
	int res;

	if (addr & (bytes - 1)) {
		lse_send_sigbus(regs, raw_addr);
		return 0;
	}
	if (!access_ok(VERIFY_WRITE, (void __user *)addr, bytes)) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	while (1) {
		res = lse_ldop_attempt(size, opc, addr, op, &old);
		if (res != -EAGAIN)
			break;
		if (signal_pending(current))
			return 0;
		cond_resched();
	}

	if (res < 0) {
		lse_send_sigsegv(regs, raw_addr);
		return 0;
	}

	lse_write_reg(regs, rt, old, size);
	regs->pc += 4;
	return 0;
}

static void dotprod_compute(unsigned int rd, unsigned int rn, unsigned int rm,
			    bool is_unsigned, bool q, bool by_elem,
			    unsigned int idx)
{
	u8 vn[16], vm[16];
	u32 vd[4], res[4] = { 0, 0, 0, 0 };
	unsigned int lanes = q ? 4 : 2;
	unsigned int e, k;

	preempt_disable();
	fpsimd_preserve_current_state();

	memcpy(vn, &current->thread.fpsimd_state.vregs[rn], sizeof(vn));
	memcpy(vm, &current->thread.fpsimd_state.vregs[rm], sizeof(vm));
	memcpy(vd, &current->thread.fpsimd_state.vregs[rd], sizeof(vd));

	for (e = 0; e < lanes; e++) {
		u32 acc = vd[e];
		unsigned int m_base = by_elem ? (4 * idx) : (4 * e);

		for (k = 0; k < 4; k++) {
			if (is_unsigned)
				acc += (u32)vn[4 * e + k] * (u32)vm[m_base + k];
			else
				acc += (u32)((s32)(s8)vn[4 * e + k] *
					     (s32)(s8)vm[m_base + k]);
		}
		res[e] = acc;
	}

	memcpy(&current->thread.fpsimd_state.vregs[rd], res, sizeof(res));
	fpsimd_update_current_state(&current->thread.fpsimd_state);
	preempt_enable();
}

static int dotprod_vec_handler(struct pt_regs *regs, u32 instr)
{
	bool q = (instr >> 30) & 1;
	bool is_unsigned = (instr >> 29) & 1;
	unsigned int rm = (instr >> 16) & 0x1f;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rd = instr & 0x1f;

	dotprod_compute(rd, rn, rm, is_unsigned, q, false, 0);
	regs->pc += 4;
	return 0;
}

static int dotprod_elem_handler(struct pt_regs *regs, u32 instr)
{
	bool q = (instr >> 30) & 1;
	bool is_unsigned = (instr >> 29) & 1;
	unsigned int rm = (instr >> 16) & 0x0f;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rd = instr & 0x1f;
	unsigned int idx = (((instr >> 11) & 1) << 1) | ((instr >> 21) & 1);

	dotprod_compute(rd, rn, rm, is_unsigned, q, true, idx);
	regs->pc += 4;
	return 0;
}

static void fp16_sign_op(unsigned int rd, unsigned int rn,
			 unsigned int lanes, bool is_neg)
{
	u16 vn[8], res[8] = { 0 };
	unsigned int i;

	preempt_disable();
	fpsimd_preserve_current_state();

	memcpy(vn, &current->thread.fpsimd_state.vregs[rn], sizeof(vn));
	for (i = 0; i < lanes; i++)
		res[i] = is_neg ? (vn[i] ^ 0x8000) : (vn[i] & 0x7fff);

	memcpy(&current->thread.fpsimd_state.vregs[rd], res, sizeof(res));
	fpsimd_update_current_state(&current->thread.fpsimd_state);
	preempt_enable();
}

static int fp16_vec_absneg_handler(struct pt_regs *regs, u32 instr)
{
	bool q = (instr >> 30) & 1;
	bool is_neg = (instr >> 29) & 1;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rd = instr & 0x1f;

	fp16_sign_op(rd, rn, q ? 8 : 4, is_neg);
	regs->pc += 4;
	return 0;
}

static int fp16_scalar_absneg_handler(struct pt_regs *regs, u32 instr,
				      bool is_neg)
{
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rd = instr & 0x1f;

	fp16_sign_op(rd, rn, 1, is_neg);
	regs->pc += 4;
	return 0;
}

int arm64_emulate_lse_rcpc(struct pt_regs *regs, u32 instr)
{
	if ((instr & 0x3ffffc00) == 0x38bfc000)
		return rcpc_ldapr_fast(regs, instr);
	if ((instr & 0x3f208c00) == 0x38200000)
		return lse_ldop_handler(regs, instr);
	if ((instr & 0x3fa07c00) == 0x08a07c00)
		return lse_cas_handler(regs, instr);
	if ((instr & 0x3f20fc00) == 0x38208000)
		return lse_swp_handler(regs, instr);
	if ((instr & 0x3fe00c00) == 0x19400000)
		return rcpc_ldapur_fast(regs, instr);
	if ((instr & 0x3fe00c00) == 0x19000000)
		return rcpc_stlur_fast(regs, instr);
	if ((instr & 0xbfa07c00) == 0x08207c00)
		return lse_casp_handler(regs, instr);
	if ((instr & 0x9fe0fc00) == 0x0e809400)
		return dotprod_vec_handler(regs, instr);
	if ((instr & 0x9fd0f400) == 0x0f80e000)
		return dotprod_elem_handler(regs, instr);
	if ((instr & 0x9ffffc00) == 0x0ef8f800)
		return fp16_vec_absneg_handler(regs, instr);
	if ((instr & 0xfffffc00) == 0x1ee0c000)
		return fp16_scalar_absneg_handler(regs, instr, false);
	if ((instr & 0xfffffc00) == 0x1ee14000)
		return fp16_scalar_absneg_handler(regs, instr, true);

	return 1;
}

static int __init lse_emulator_init(void)
{
	pr_info("ARMv8.1-A LSE + ARMv8.2-A DotProd/FP16(FABS/FNEG) fast emulation initialized\n");
	return 0;
}
core_initcall(lse_emulator_init);
