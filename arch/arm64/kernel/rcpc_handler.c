/*
 * ARMv8.3-A RCpc (Release Consistent Processor Consistent) Fast Emulation
 * Supports:
 *   LDAPR / LDAPRB / LDAPRH [Xn|SP]
 *   LDAPUR / LDAPURB / LDAPURH [Xn|SP, #simm9]
 *   STLUR / STLURB / STLURH [Xn|SP, #simm9]
 *
 * Uses inline LDAR/STLR for naturally aligned user addresses (avoiding PAN
 * copy_from_user/dmb overhead) with copy_from_user/copy_to_user fallback
 * for unaligned accesses.
 */

#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#include <linux/sched.h>
#include <linux/signal.h>
#include <linux/uaccess.h>
#include <asm/system_misc.h>
#include <asm/traps.h>
#include <asm/uaccess.h>

static void rcpc_send_sigsegv(struct pt_regs *regs, unsigned long raw_addr)
{
	siginfo_t info;
	unsigned long addr = untagged_addr(raw_addr);

	down_read(&current->mm->mmap_sem);
	info.si_code = find_vma(current->mm, addr) ? SEGV_ACCERR : SEGV_MAPERR;
	up_read(&current->mm->mmap_sem);

	info.si_signo = SIGSEGV;
	info.si_errno = 0;
	info.si_addr = (void __user *)raw_addr;

	arm64_notify_die("RCpc emulation memory fault", regs, &info, 0);
}

#define __rcpc_ldar_asm(sz_sfx, wpre, val, addr, err)			\
do {									\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	ldar" sz_sfx "	%" wpre "0, [%2]\n"			\
	"	mov		%w1, #0\n"				\
	"1:\n"								\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"2:	mov		%w1, %w3\n"				\
	"	b		1b\n"					\
	"	.popsection\n"						\
	_ASM_EXTABLE(0b, 2b)						\
	: "=&r" (val), "=&r" (err)					\
	: "r" (addr), "i" (-EFAULT)					\
	: "memory");							\
	uaccess_disable();						\
} while (0)

#define __rcpc_stlr_asm(sz_sfx, wpre, val, addr, err)			\
do {									\
	uaccess_enable();						\
	__asm__ __volatile__(						\
	"0:	stlr" sz_sfx "	%" wpre "1, [%2]\n"			\
	"	mov		%w0, #0\n"				\
	"1:\n"								\
	"	.pushsection	.fixup, \"ax\"\n"			\
	"	.align		2\n"					\
	"2:	mov		%w0, %w3\n"				\
	"	b		1b\n"					\
	"	.popsection\n"						\
	_ASM_EXTABLE(0b, 2b)						\
	: "=&r" (err)							\
	: "r" (val), "r" (addr), "i" (-EFAULT)				\
	: "memory");							\
	uaccess_disable();						\
} while (0)

static int rcpc_read_mem(struct pt_regs *regs, unsigned long raw_addr,
			 unsigned int size, u64 *out)
{
	unsigned long addr = untagged_addr(raw_addr);
	unsigned int bytes = 1U << size;
	u64 val = 0;
	int err = 0;

	if (!access_ok(VERIFY_READ, (void __user *)addr, bytes)) {
		rcpc_send_sigsegv(regs, raw_addr);
		return -EFAULT;
	}

	if ((addr & (bytes - 1)) == 0) {
		switch (size) {
		case 0:
			__rcpc_ldar_asm("b", "w", val, addr, err);
			break;
		case 1:
			__rcpc_ldar_asm("h", "w", val, addr, err);
			break;
		case 2:
			__rcpc_ldar_asm("", "w", val, addr, err);
			break;
		default:
			__rcpc_ldar_asm("", "", val, addr, err);
			break;
		}
		if (err < 0) {
			rcpc_send_sigsegv(regs, raw_addr);
			return -EFAULT;
		}
		*out = val;
		return 0;
	}

	switch (size) {
	case 0: {
		u8 v8;
		if (copy_from_user(&v8, (void __user *)addr, sizeof(v8)))
			err = -EFAULT;
		val = v8;
		break;
	}
	case 1: {
		u16 v16;
		if (copy_from_user(&v16, (void __user *)addr, sizeof(v16)))
			err = -EFAULT;
		val = v16;
		break;
	}
	case 2: {
		u32 v32;
		if (copy_from_user(&v32, (void __user *)addr, sizeof(v32)))
			err = -EFAULT;
		val = v32;
		break;
	}
	default: {
		u64 v64;
		if (copy_from_user(&v64, (void __user *)addr, sizeof(v64)))
			err = -EFAULT;
		val = v64;
		break;
	}
	}

	if (err < 0) {
		rcpc_send_sigsegv(regs, raw_addr);
		return -EFAULT;
	}

	dmb(ishld);
	*out = val;
	return 0;
}

int rcpc_ldapr_fast(struct pt_regs *regs, u32 instr)
{
	unsigned int size = (instr >> 30) & 3;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	unsigned long raw_addr = (rn == 31) ? regs->sp : regs->regs[rn];
	u64 val = 0;

	if (rcpc_read_mem(regs, raw_addr, size, &val) < 0)
		return 0;

	if (rt != 31)
		regs->regs[rt] = (size == 3) ? val : (u32)val;

	regs->pc += 4;
	return 0;
}

int rcpc_ldapur_fast(struct pt_regs *regs, u32 instr)
{
	unsigned int size = (instr >> 30) & 3;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	int simm9 = (int)((instr >> 12) & 0x1ff);
	unsigned long raw_addr = (rn == 31) ? regs->sp : regs->regs[rn];
	u64 val = 0;

	if (simm9 & 0x100)
		simm9 -= 0x200;
	raw_addr += simm9;

	if (rcpc_read_mem(regs, raw_addr, size, &val) < 0)
		return 0;

	if (rt != 31)
		regs->regs[rt] = (size == 3) ? val : (u32)val;

	regs->pc += 4;
	return 0;
}

int rcpc_stlur_fast(struct pt_regs *regs, u32 instr)
{
	unsigned int size = (instr >> 30) & 3;
	unsigned int rn = (instr >> 5) & 0x1f;
	unsigned int rt = instr & 0x1f;
	int simm9 = (int)((instr >> 12) & 0x1ff);
	unsigned long raw_addr = (rn == 31) ? regs->sp : regs->regs[rn];
	unsigned long addr;
	unsigned int bytes = 1U << size;
	u64 val = (rt == 31) ? 0 : regs->regs[rt];
	int err = 0;

	if (simm9 & 0x100)
		simm9 -= 0x200;
	raw_addr += simm9;
	addr = untagged_addr(raw_addr);

	if (!access_ok(VERIFY_WRITE, (void __user *)addr, bytes)) {
		rcpc_send_sigsegv(regs, raw_addr);
		return 0;
	}

	if ((addr & (bytes - 1)) == 0) {
		switch (size) {
		case 0:
			__rcpc_stlr_asm("b", "w", val, addr, err);
			break;
		case 1:
			__rcpc_stlr_asm("h", "w", val, addr, err);
			break;
		case 2:
			__rcpc_stlr_asm("", "w", val, addr, err);
			break;
		default:
			__rcpc_stlr_asm("", "", val, addr, err);
			break;
		}
		if (err < 0) {
			rcpc_send_sigsegv(regs, raw_addr);
			return 0;
		}
		regs->pc += 4;
		return 0;
	}

	dmb(ish);

	switch (size) {
	case 0: {
		u8 v8 = (u8)val;
		if (copy_to_user((void __user *)addr, &v8, sizeof(v8)))
			err = -EFAULT;
		break;
	}
	case 1: {
		u16 v16 = (u16)val;
		if (copy_to_user((void __user *)addr, &v16, sizeof(v16)))
			err = -EFAULT;
		break;
	}
	case 2: {
		u32 v32 = (u32)val;
		if (copy_to_user((void __user *)addr, &v32, sizeof(v32)))
			err = -EFAULT;
		break;
	}
	default:
		if (copy_to_user((void __user *)addr, &val, sizeof(val)))
			err = -EFAULT;
		break;
	}

	if (err < 0) {
		rcpc_send_sigsegv(regs, raw_addr);
		return 0;
	}

	regs->pc += 4;
	return 0;
}

static int __init rcpc_emulator_init(void)
{
	pr_info("ARMv8.3-A RCpc fast emulation initialized (ldapr, ldapur, stlur)\n");
	return 0;
}
core_initcall(rcpc_emulator_init);
