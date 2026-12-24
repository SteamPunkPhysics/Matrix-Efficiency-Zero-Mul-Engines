//! Pure-Rust `#![no_std]` Hardware `SM 8.0+` BF16 Tensor-Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//! + `ldmatrix.sync.aligned.m8n8.{x4,x2}.shared.b16`) On-Chip Zero-Scratch `.shared`-SRAM Codebook GEMM & Fused SwiGLU Kernels.
//!
//! Architectural Properties:
//! - **Native 32-Bit `.shared` State-Space (`LDS`/`STS`/`LDSM`)**: Eliminates 64-bit generic `cvta.shared.u64` `LD`/`ST`
//!   translation stalls and cuts 64-bit `%rd` register pressure so SMs sustain full target CTA occupancy.
//! - **`BM = 64, blockDim = 256` (`8` Warps) Linear Schedule (`38,912 B` `cb10`/`cb11`, `45,056 B` `cb12` -> `2` CTAs = `16` Warps/SM)**:
//!   - Cuts global/L2 `X` activation traffic and CTA barriers by `4x` vs. `BM = 16`.
//!   - Stages `4,096 B` `x_smem` in **1 single `ld.global.nc.v4.u32` vector load per thread (`0` loop)**.
//!   - Reuses a single `ldmatrix.x4` (`a0..a3`) across up to `4` `n=8` Tensor-Core tiles (`32` drives) in registers (`4x` fewer `W` loads).

#![no_std]
#![feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)]

use core::arch::asm;
use core::arch::nvptx::{_block_idx_x, _thread_idx_x};

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[inline(always)]
unsafe fn syncthreads_ptx() {
    core::arch::nvptx::_syncthreads();
}

#[inline(always)]
unsafe fn warp_sync_ptx() {
    asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn block_idx_y_ptx() -> u32 {
    let out: u32;
    asm!("mov.u32 {out}, %ctaid.y;", out = out(reg32) out, options(nostack, nomem, pure));
    out
}

#[inline(always)]
unsafe fn grid_dim_x_ptx() -> u32 {
    let out: u32;
    asm!("mov.u32 {out}, %nctaid.x;", out = out(reg32) out, options(nostack, nomem, pure));
    out
}

#[inline(always)]
unsafe fn ld_shared_u16(sh_addr: u32) -> u16 {
    let v: u16;
    asm!(
        "ld.shared.u16 {v}, [{p}];",
        v = out(reg16) v,
        p = in(reg32) sh_addr,
        options(nostack, readonly)
    );
    v
}

#[inline(always)]
unsafe fn st_shared_u16(sh_addr: u32, val: u16) {
    asm!(
        "st.shared.u16 [{p}], {v};",
        p = in(reg32) sh_addr,
        v = in(reg16) val,
        options(nostack)
    );
}

#[inline(always)]
unsafe fn ld_shared_f32(sh_addr: u32) -> f32 {
    let bits: u32;
    asm!(
        "ld.shared.u32 {v}, [{p}];",
        v = out(reg32) bits,
        p = in(reg32) sh_addr,
        options(nostack, readonly)
    );
    f32::from_bits(bits)
}

#[inline(always)]
unsafe fn st_shared_v4_u32(sh_addr: u32, v0: u32, v1: u32, v2: u32, v3: u32) {
    asm!(
        "st.shared.v4.u32 [{p}], {{{v0}, {v1}, {v2}, {v3}}};",
        p = in(reg32) sh_addr,
        v0 = in(reg32) v0,
        v1 = in(reg32) v1,
        v2 = in(reg32) v2,
        v3 = in(reg32) v3,
        options(nostack)
    );
}

#[inline(always)]
unsafe fn st_shared_v4_f32(sh_addr: u32, f0: f32, f1: f32, f2: f32, f3: f32) {
    st_shared_v4_u32(sh_addr, f0.to_bits(), f1.to_bits(), f2.to_bits(), f3.to_bits());
}

#[inline(always)]
unsafe fn ldmatrix_x4_shared_b16(sh_addr: u32) -> (u32, u32, u32, u32) {
    let r0: u32;
    let r1: u32;
    let r2: u32;
    let r3: u32;
    asm!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
        r0 = out(reg32) r0,
        r1 = out(reg32) r1,
        r2 = out(reg32) r2,
        r3 = out(reg32) r3,
        p = in(reg32) sh_addr,
        options(nostack, readonly)
    );
    (r0, r1, r2, r3)
}

#[inline(always)]
unsafe fn ldmatrix_x2_shared_b16(sh_addr: u32) -> (u32, u32) {
    let r0: u32;
    let r1: u32;
    asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{p}];",
        r0 = out(reg32) r0,
        r1 = out(reg32) r1,
        p = in(reg32) sh_addr,
        options(nostack, readonly)
    );
    (r0, r1)
}

#[inline(always)]
unsafe fn ld_nc_v4_u32(p: *const u32) -> (u32, u32, u32, u32) {
    let v0: u32;
    let v1: u32;
    let v2: u32;
    let v3: u32;
    asm!(
        "ld.global.nc.v4.u32 {{{v0}, {v1}, {v2}, {v3}}}, [{p}];",
        v0 = out(reg32) v0,
        v1 = out(reg32) v1,
        v2 = out(reg32) v2,
        v3 = out(reg32) v3,
        p = in(reg64) p,
        options(nostack, readonly)
    );
    (v0, v1, v2, v3)
}

#[inline(always)]
unsafe fn ld_nc_u32(p: *const u32) -> u32 {
    let v: u32;
    asm!(
        "ld.global.nc.u32 {v}, [{p}];",
        v = out(reg32) v,
        p = in(reg64) p,
        options(nostack, readonly)
    );
    v
}

#[inline(always)]
unsafe fn ld_nc_u16(p: *const u16) -> u16 {
    let v: u16;
    asm!(
        "ld.global.nc.u16 {v}, [{p}];",
        v = out(reg16) v,
        p = in(reg64) p,
        options(nostack, readonly)
    );
    v
}

#[inline(always)]
unsafe fn load_x_pair_nc_u32(
    x_bf16: *const u16,
    g_drv: u32,
    nd_u32: u32,
    col: u32,
    k_u32: u32,
) -> u32 {
    if g_drv >= nd_u32 || col >= k_u32 {
        return 0u32;
    }
    let off = (g_drv as usize) * (k_u32 as usize) + (col as usize);
    let p = x_bf16.add(off);
    if col + 2 <= k_u32 && ((p as usize) & 3) == 0 {
        ld_nc_u32(p as *const u32)
    } else {
        let lo = ld_nc_u16(p) as u32;
        let hi = if col + 1 < k_u32 {
            ld_nc_u16(p.add(1)) as u32
        } else {
            0u32
        };
        lo | (hi << 16)
    }
}

/// 32-bit `.shared` byte offset for XOR-swizzled `w_smem` (`[rows, 128 u32]`, `0` padding bytes, `0` bank conflicts).
#[inline(always)]
fn w_sh_u32_byte_off(w_sh_base: u32, row: u32, col_u32: u32) -> u32 {
    w_sh_base + (((row << 7) | (col_u32 ^ ((row & 7) << 2))) << 2)
}

#[inline(always)]
fn w_sh_u16_byte_off(w_sh_base: u32, row: u32, col_u16: u32) -> u32 {
    w_sh_base + (((row << 8) | (col_u16 ^ ((row & 7) << 3))) << 1)
}

/// 32-bit `.shared` byte offset for XOR-swizzled `4,096 B` `x_smem` (`1,024 u32`, `0` bank conflicts across all 4 gears).
#[inline(always)]
fn x_sh_u32_byte_off(x_sh_base: u32, local_drv: u32, col_u32_sub: u32, u32_shift: u32) -> u32 {
    let idx = if u32_shift == 4 {
        (local_drv << 4) | (col_u32_sub ^ (((local_drv >> 1) & 3) << 2))
    } else {
        (local_drv << u32_shift) | (col_u32_sub ^ ((local_drv & 7) << 2))
    };
    x_sh_base + (idx << 2)
}

/// Single-vector-per-thread (`256` threads x `16 B` = `4,096 B`, `0` loop!) coalesced staging of `[BN, K_SUB]` `X` into `x_smem`.
#[inline(always)]
unsafe fn stage_x_subchunk_smem_256(
    x_bf16: *const u16,
    x_sh_base: u32,
    tid: u32,
    cta_n: u32,
    nd_u32: u32,
    k_col_sub_base: u32,
    k_u32: u32,
    u32_shift: u32,
) {
    let vec_shift = u32_shift - 2;
    let vec_mask = (1u32 << vec_shift) - 1;
    let local_drv = tid >> vec_shift;
    let col_u32_sub = (tid & vec_mask) << 2;
    let g_drv = cta_n + local_drv;
    let g_col = k_col_sub_base + (col_u32_sub << 1);
    let dst_sh = x_sh_u32_byte_off(x_sh_base, local_drv, col_u32_sub, u32_shift);
    let (v0, v1, v2, v3) = if g_drv < nd_u32 && g_col + 8 <= k_u32 {
        let p = x_bf16.add((g_drv as usize) * (k_u32 as usize) + (g_col as usize));
        if ((p as usize) & 15) == 0 {
            ld_nc_v4_u32(p as *const u32)
        } else {
            (
                load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col, k_u32),
                load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col + 2, k_u32),
                load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col + 4, k_u32),
                load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col + 6, k_u32),
            )
        }
    } else {
        (
            load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col, k_u32),
            load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col + 2, k_u32),
            load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col + 4, k_u32),
            load_x_pair_nc_u32(x_bf16, g_drv, nd_u32, g_col + 6, k_u32),
        )
    };
    st_shared_v4_u32(dst_sh, v0, v1, v2, v3);
}

/// Two-vector-per-thread (`128` threads x `32 B` = `4,096 B`) coalesced staging of `[BN, K_SUB]` `X` into `x_smem` (for MLP).
#[inline(always)]
unsafe fn stage_x_subchunk_smem_128(
    x_bf16: *const u16,
    x_sh_base: u32,
    tid: u32,
    cta_n: u32,
    nd_u32: u32,
    k_col_sub_base: u32,
    k_u32: u32,
    u32_shift: u32,
) {
    stage_x_subchunk_smem_256(x_bf16, x_sh_base, tid, cta_n, nd_u32, k_col_sub_base, k_u32, u32_shift);
    stage_x_subchunk_smem_256(x_bf16, x_sh_base, tid + 128, cta_n, nd_u32, k_col_sub_base, k_u32, u32_shift);
}

#[inline(always)]
unsafe fn resolve_tile_mn_swizzled(tiles_m: u32, tiles_n: u32) -> (u32, u32) {
    let pid = block_idx_y_ptx() * grid_dim_x_ptx() + (_block_idx_x() as u32);
    let total = tiles_m * tiles_n;
    if pid >= total {
        return (tiles_m, tiles_n);
    }
    if tiles_n <= 1 {
        return (pid, 0);
    }
    let group_m = 8u32;
    let num_pid_in_group = group_m * tiles_n;
    if num_pid_in_group == 0 {
        return (tiles_m, tiles_n);
    }
    let group_id = pid / num_pid_in_group;
    let pid_in_group = pid - group_id * num_pid_in_group;
    let first_pid_m = group_id * group_m;
    if first_pid_m >= tiles_m {
        return (tiles_m, tiles_n);
    }
    let rem_m = tiles_m - first_pid_m;
    let group_size_m = if rem_m < group_m { rem_m } else { group_m };
    if group_size_m == 0 {
        return (tiles_m, tiles_n);
    }
    let block_n = pid_in_group / group_size_m;
    let block_m = first_pid_m + (pid_in_group - block_n * group_size_m);
    (block_m, block_n)
}

#[inline(always)]
fn select_bn_gear_4way(num_drives: u32) -> (u32, u32) {
    if num_drives <= 8 {
        (8, 3)
    } else if num_drives <= 16 {
        (16, 4)
    } else if num_drives <= 32 {
        (32, 5)
    } else {
        (64, 6)
    }
}

/// Parameters for `8`-warp `BM = 64` Linear (`m_grp = warp_id >> 1` in `0..3`, `n_half = warp_id & 1` in `0..1`):
/// Returns `(xn0, u32_shift, n_sub_chunks, sub_cols_u16, warp_sub_k_off, ks_per_sub, n_tiles_per_warp)`.
#[inline(always)]
fn linear_8warp_gear_params(bn_u32: u32, n_half: u32) -> (u32, u32, u32, u32, u32, u32, u32) {
    if bn_u32 == 8 {
        (0, 7, 1, 256, n_half * 128, 8, 1)
    } else if bn_u32 == 16 {
        (n_half * 8, 6, 2, 128, 0, 8, 1)
    } else if bn_u32 == 32 {
        (n_half * 16, 5, 4, 64, 0, 4, 2)
    } else {
        (n_half * 32, 4, 8, 32, 0, 2, 4)
    }
}

/// Parameters for `4`-warp `BM_inter = 16` Gated-MLP:
/// Returns `(xn0, u32_shift, n_sub_chunks, sub_cols_u16, warp_sub_k_off, ks_per_sub, has_second_n)`.
#[inline(always)]
fn mlp_4warp_gear_params(bn_u32: u32, warp_id: u32) -> (u32, u32, u32, u32, u32, u32, bool) {
    if bn_u32 == 8 {
        (0, 7, 1, 256, warp_id * 64, 4, false)
    } else if bn_u32 == 16 {
        ((warp_id & 1) * 8, 6, 2, 128, (warp_id >> 1) * 64, 4, false)
    } else if bn_u32 == 32 {
        (warp_id * 8, 5, 4, 64, 0, 4, false)
    } else {
        (warp_id * 16, 4, 8, 32, 0, 2, true)
    }
}

#[inline(always)]
fn bf16_bits_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16_rne_ptx(val: f32) -> u16 {
    let bits = val.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    if abs_bits == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFFu32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline(always)]
unsafe fn silu_mul_f32_ptx(g: f32, u: f32) -> f32 {
    let neg_g_log2e = (-g * 1.4426950408889634f32).to_bits();
    let g_bits = g.to_bits();
    let u_bits = u.to_bits();
    let out_bits: u32;
    asm!(
        "{{\n\t.reg .f32 %ft, %fe, %fd, %fg, %fs, %fu, %fo;\n\tmov.b32 %ft, {t};\n\tmov.b32 %fg, {gb};\n\tmov.b32 %fu, {ub};\n\tex2.approx.f32 %fe, %ft;\n\tadd.rn.f32 %fd, %fe, 0f3F800000;\n\tdiv.rn.f32 %fs, %fg, %fd;\n\tmul.rn.f32 %fo, %fs, %fu;\n\tmov.b32 {out}, %fo;\n\t}}",
        out = out(reg32) out_bits,
        t = in(reg32) neg_g_log2e,
        gb = in(reg32) g_bits,
        ub = in(reg32) u_bits,
        options(nostack, nomem, pure)
    );
    f32::from_bits(out_bits)
}

#[inline(always)]
unsafe fn mma_m16n8k16_bf16_ptx(
    d0: &mut f32,
    d1: &mut f32,
    d2: &mut f32,
    d3: &mut f32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) {
    asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n\t\
             {{{d0}, {d1}, {d2}, {d3}}},\n\t\
             {{{a0}, {a1}, {a2}, {a3}}},\n\t\
             {{{b0}, {b1}}},\n\t\
             {{{d0}, {d1}, {d2}, {d3}}};",
        d0 = inout(reg32) *d0,
        d1 = inout(reg32) *d1,
        d2 = inout(reg32) *d2,
        d3 = inout(reg32) *d3,
        a0 = in(reg32) a0,
        a1 = in(reg32) a1,
        a2 = in(reg32) a2,
        a3 = in(reg32) a3,
        b0 = in(reg32) b0,
        b1 = in(reg32) b1,
        options(nostack, nomem)
    );
}

#[inline(always)]
unsafe fn read_tail_col(tail_col_ptr: *const u8, tail_cols_is_u16: u32, idx: u32) -> u32 {
    if tail_cols_is_u16 != 0 {
        (*(tail_col_ptr as *const u16).add(idx as usize)) as u32
    } else {
        *(tail_col_ptr as *const u32).add(idx as usize)
    }
}

#[inline(always)]
unsafe fn scatter_tail_stripe_grouped<const GROUP_W: u32>(
    tail_col_ptr: *const u8,
    tail_cols_is_u16: u32,
    tail_val_u16: *const u16,
    w_sh_base: u32,
    t_row: u32,
    t_sub: u32,
    t_base: &mut u32,
    t_end: u32,
    k_stripe: u32,
    k_hi: u32,
) {
    let mut base = *t_base;
    while base < t_end {
        let c_first = read_tail_col(tail_col_ptr, tail_cols_is_u16, base);
        if c_first >= k_hi {
            break;
        }
        let rem = t_end - base;
        let max_step = if rem < GROUP_W { rem } else { GROUP_W };
        let c_last = read_tail_col(tail_col_ptr, tail_cols_is_u16, base + max_step - 1);
        let step = if c_last < k_hi {
            max_step
        } else {
            let mut cnt = 0u32;
            while cnt < max_step
                && read_tail_col(tail_col_ptr, tail_cols_is_u16, base + cnt) < k_hi
            {
                cnt += 1;
            }
            cnt
        };
        let idx = base + t_sub;
        if idx < base + step {
            let tcol = read_tail_col(tail_col_ptr, tail_cols_is_u16, idx);
            if tcol >= k_stripe && tcol < k_hi {
                st_shared_u16(
                    w_sh_u16_byte_off(w_sh_base, t_row, tcol - k_stripe),
                    *tail_val_u16.add(idx as usize),
                );
            }
        }
        base += step;
        if step < GROUP_W {
            break;
        }
    }
    *t_base = base;
}

#[inline(always)]
fn pack_u16x8_to_u32x4_bounded(
    u0: u16,
    u1: u16,
    u2: u16,
    u3: u16,
    u4: u16,
    u5: u16,
    u6: u16,
    u7: u16,
    col_lo: u32,
    k_u32: u32,
) -> (u32, u32, u32, u32) {
    if col_lo + 8 <= k_u32 {
        (
            (u0 as u32) | ((u1 as u32) << 16),
            (u2 as u32) | ((u3 as u32) << 16),
            (u4 as u32) | ((u5 as u32) << 16),
            (u6 as u32) | ((u7 as u32) << 16),
        )
    } else {
        let m = |v: u16, off: u32| -> u32 {
            if col_lo + off < k_u32 { v as u32 } else { 0u32 }
        };
        (
            m(u0, 0) | (m(u1, 1) << 16),
            m(u2, 2) | (m(u3, 3) << 16),
            m(u4, 4) | (m(u5, 5) << 16),
            m(u6, 6) | (m(u7, 7) << 16),
        )
    }
}

#[inline(always)]
unsafe fn unpack_cb10_lane8_u16x2(
    sb: *const u32,
    lane: u32,
    cb_sh_base: u32,
    is_cb11: bool,
    col_lo: u32,
    k_u32: u32,
) -> (u32, u32, u32, u32) {
    let l_us = lane as usize;
    let w0 = ld_nc_u32(sb.add(l_us));
    let w1 = ld_nc_u32(sb.add(32 + l_us));
    if !is_cb11 {
        let h2 = ld_nc_u16((sb.add(64) as *const u16).add(l_us)) as u32;
        let rd = |j: u32, byte_val: u32| -> u16 {
            let c = byte_val | ((h2 >> j) & 0x0100);
            let sbit = (((h2 >> j) & 1) as u16) << 15;
            sbit | ld_shared_u16(cb_sh_base + (c << 1))
        };
        pack_u16x8_to_u32x4_bounded(
            rd(0, w0 & 0xFF),
            rd(1, (w0 >> 8) & 0xFF),
            rd(2, (w0 >> 16) & 0xFF),
            rd(3, (w0 >> 24) & 0xFF),
            rd(4, w1 & 0xFF),
            rd(5, (w1 >> 8) & 0xFF),
            rd(6, (w1 >> 16) & 0xFF),
            rd(7, (w1 >> 24) & 0xFF),
            col_lo,
            k_u32,
        )
    } else {
        let s8 = (*((sb.add(64) as *const u8).add(l_us))) as u32;
        let hi16 = ld_nc_u16((sb.add(72) as *const u16).add(l_us)) as u32;
        let rd = |j: u32, byte_val: u32| -> u16 {
            let hi2 = (hi16 >> (2 * j)) & 0x3;
            let c = byte_val | (hi2 << 8);
            let sbit = (((s8 >> j) & 1) as u16) << 15;
            sbit | ld_shared_u16(cb_sh_base + (c << 1))
        };
        pack_u16x8_to_u32x4_bounded(
            rd(0, w0 & 0xFF),
            rd(1, (w0 >> 8) & 0xFF),
            rd(2, (w0 >> 16) & 0xFF),
            rd(3, (w0 >> 24) & 0xFF),
            rd(4, w1 & 0xFF),
            rd(5, (w1 >> 8) & 0xFF),
            rd(6, (w1 >> 16) & 0xFF),
            rd(7, (w1 >> 24) & 0xFF),
            col_lo,
            k_u32,
        )
    }
}

#[inline(always)]
unsafe fn unpack_cb12_lane8_u16x2(
    sb: *const u32,
    lane: u32,
    cb_sh_base: u32,
    col_lo: u32,
    k_u32: u32,
) -> (u32, u32, u32, u32) {
    let l_us = lane as usize;
    let w0 = ld_nc_u32(sb.add(l_us));
    let w1 = ld_nc_u32(sb.add(32 + l_us));
    let w2 = ld_nc_u32(sb.add(64 + l_us));
    let u0 = ld_shared_u16(cb_sh_base + ((w0 & 0xFFF) << 1));
    let u1 = ld_shared_u16(cb_sh_base + (((w0 >> 12) & 0xFFF) << 1));
    let u2 = ld_shared_u16(cb_sh_base + (((w0 >> 24) | ((w1 & 0xF) << 8)) << 1));
    let u3 = ld_shared_u16(cb_sh_base + (((w1 >> 4) & 0xFFF) << 1));
    let u4 = ld_shared_u16(cb_sh_base + (((w1 >> 16) & 0xFFF) << 1));
    let u5 = ld_shared_u16(cb_sh_base + (((w1 >> 28) | ((w2 & 0xFF) << 4)) << 1));
    let u6 = ld_shared_u16(cb_sh_base + (((w2 >> 8) & 0xFFF) << 1));
    let u7 = ld_shared_u16(cb_sh_base + ((w2 >> 20) << 1));
    pack_u16x8_to_u32x4_bounded(u0, u1, u2, u3, u4, u5, u6, u7, col_lo, k_u32)
}

#[inline(always)]
unsafe fn store_mma_subtile_linear(
    out_bf16: *mut u16,
    bias_u16: *const u16,
    has_bias: u32,
    m_u32: u32,
    nd_u32: u32,
    g_row_base: u32,
    g_drv_base: u32,
    group_id: u32,
    tid_in_grp: u32,
    acc: (f32, f32, f32, f32),
) {
    let r_top = g_row_base + group_id;
    let r_bot = r_top + 8;
    let d0 = g_drv_base + (tid_in_grp << 1);
    let d1 = d0 + 1;
    let m_us = m_u32 as usize;

    if r_top < m_u32 {
        let b_top = if has_bias != 0 && !bias_u16.is_null() {
            bf16_bits_to_f32(*bias_u16.add(r_top as usize))
        } else {
            0.0f32
        };
        if d0 < nd_u32 {
            *out_bf16.add((d0 as usize) * m_us + (r_top as usize)) =
                f32_to_bf16_rne_ptx(acc.0 + b_top);
        }
        if d1 < nd_u32 {
            *out_bf16.add((d1 as usize) * m_us + (r_top as usize)) =
                f32_to_bf16_rne_ptx(acc.1 + b_top);
        }
    }
    if r_bot < m_u32 {
        let b_bot = if has_bias != 0 && !bias_u16.is_null() {
            bf16_bits_to_f32(*bias_u16.add(r_bot as usize))
        } else {
            0.0f32
        };
        if d0 < nd_u32 {
            *out_bf16.add((d0 as usize) * m_us + (r_bot as usize)) =
                f32_to_bf16_rne_ptx(acc.2 + b_bot);
        }
        if d1 < nd_u32 {
            *out_bf16.add((d1 as usize) * m_us + (r_bot as usize)) =
                f32_to_bf16_rne_ptx(acc.3 + b_bot);
        }
    }
}

#[inline(always)]
unsafe fn store_mma_subtile_swiglu(
    out_bf16: *mut u16,
    bias_u16: *const u16,
    has_bias: u32,
    inter_u32: u32,
    nd_u32: u32,
    g_ch_base: u32,
    g_drv_base: u32,
    group_id: u32,
    tid_in_grp: u32,
    gate_acc: (f32, f32, f32, f32),
    up_acc: (f32, f32, f32, f32),
) {
    let ch_top = g_ch_base + group_id;
    let ch_bot = ch_top + 8;
    let d0 = g_drv_base + (tid_in_grp << 1);
    let d1 = d0 + 1;
    let inter_us = inter_u32 as usize;

    if ch_top < inter_u32 {
        let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
            (
                bf16_bits_to_f32(*bias_u16.add(ch_top as usize)),
                bf16_bits_to_f32(*bias_u16.add(inter_us + (ch_top as usize))),
            )
        } else {
            (0.0f32, 0.0f32)
        };
        if d0 < nd_u32 {
            *out_bf16.add((d0 as usize) * inter_us + (ch_top as usize)) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.0 + gb, up_acc.0 + ub));
        }
        if d1 < nd_u32 {
            *out_bf16.add((d1 as usize) * inter_us + (ch_top as usize)) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.1 + gb, up_acc.1 + ub));
        }
    }
    if ch_bot < inter_u32 {
        let (gb, ub) = if has_bias != 0 && !bias_u16.is_null() {
            (
                bf16_bits_to_f32(*bias_u16.add(ch_bot as usize)),
                bf16_bits_to_f32(*bias_u16.add(inter_us + (ch_bot as usize))),
            )
        } else {
            (0.0f32, 0.0f32)
        };
        if d0 < nd_u32 {
            *out_bf16.add((d0 as usize) * inter_us + (ch_bot as usize)) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.2 + gb, up_acc.2 + ub));
        }
        if d1 < nd_u32 {
            *out_bf16.add((d1 as usize) * inter_us + (ch_bot as usize)) =
                f32_to_bf16_rne_ptx(silu_mul_f32_ptx(gate_acc.3 + gb, up_acc.3 + ub));
        }
    }
}

#[inline(always)]
unsafe fn finish_linear_8warp_epilogue(
    bn_u32: u32,
    red_sh_base: u32,
    out_bf16: *mut u16,
    bias_u16: *const u16,
    has_bias: u32,
    m_u32: u32,
    nd_u32: u32,
    cta_m_row: u32,
    cta_n: u32,
    warp_id: u32,
    n_half: u32,
    lane: u32,
    group_id: u32,
    tid_in_grp: u32,
    xn0: u32,
    n_tiles: u32,
    acc0: (f32, f32, f32, f32),
    acc1: (f32, f32, f32, f32),
    acc2: (f32, f32, f32, f32),
    acc3: (f32, f32, f32, f32),
) {
    if bn_u32 == 8 {
        // 8 warps * 32 lanes * 16 B = 4,096 B (fits inside 32,768 B w_sh!)
        let my_off = red_sh_base + (((warp_id << 5) + lane) << 4);
        st_shared_v4_f32(my_off, acc0.0, acc0.1, acc0.2, acc0.3);
        syncthreads_ptx();
        if n_half == 0 {
            let p0 = my_off;
            let p1 = red_sh_base + ((((warp_id + 1) << 5) + lane) << 4);
            let sum = (
                ld_shared_f32(p0) + ld_shared_f32(p1),
                ld_shared_f32(p0 + 4) + ld_shared_f32(p1 + 4),
                ld_shared_f32(p0 + 8) + ld_shared_f32(p1 + 8),
                ld_shared_f32(p0 + 12) + ld_shared_f32(p1 + 12),
            );
            store_mma_subtile_linear(
                out_bf16,
                bias_u16,
                has_bias,
                m_u32,
                nd_u32,
                cta_m_row,
                cta_n,
                group_id,
                tid_in_grp,
                sum,
            );
        }
    } else {
        store_mma_subtile_linear(
            out_bf16,
            bias_u16,
            has_bias,
            m_u32,
            nd_u32,
            cta_m_row,
            cta_n + xn0,
            group_id,
            tid_in_grp,
            acc0,
        );
        if n_tiles >= 2 {
            store_mma_subtile_linear(
                out_bf16,
                bias_u16,
                has_bias,
                m_u32,
                nd_u32,
                cta_m_row,
                cta_n + xn0 + 8,
                group_id,
                tid_in_grp,
                acc1,
            );
        }
        if n_tiles >= 4 {
            store_mma_subtile_linear(
                out_bf16,
                bias_u16,
                has_bias,
                m_u32,
                nd_u32,
                cta_m_row,
                cta_n + xn0 + 16,
                group_id,
                tid_in_grp,
                acc2,
            );
            store_mma_subtile_linear(
                out_bf16,
                bias_u16,
                has_bias,
                m_u32,
                nd_u32,
                cta_m_row,
                cta_n + xn0 + 24,
                group_id,
                tid_in_grp,
                acc3,
            );
        }
    }
}

#[inline(always)]
unsafe fn finish_swiglu_4gear_epilogue(
    bn_u32: u32,
    red_sh_base: u32,
    out_bf16: *mut u16,
    bias_u16: *const u16,
    has_bias: u32,
    inter_u32: u32,
    nd_u32: u32,
    cta_ch: u32,
    cta_n: u32,
    warp_id: u32,
    lane: u32,
    group_id: u32,
    tid_in_grp: u32,
    xn0: u32,
    xn1: u32,
    gate_acc0: (f32, f32, f32, f32),
    up_acc0: (f32, f32, f32, f32),
    gate_acc1: (f32, f32, f32, f32),
    up_acc1: (f32, f32, f32, f32),
) {
    if bn_u32 == 8 {
        let my_off = red_sh_base + (((warp_id << 5) + lane) << 5);
        st_shared_v4_f32(my_off, gate_acc0.0, gate_acc0.1, gate_acc0.2, gate_acc0.3);
        st_shared_v4_f32(my_off + 16, up_acc0.0, up_acc0.1, up_acc0.2, up_acc0.3);
        syncthreads_ptx();
        if warp_id == 0 {
            let (mut g0, mut g1, mut g2, mut g3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut u0, mut u1, mut u2, mut u3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut w = 0u32;
            while w < 4 {
                let p = red_sh_base + (((w << 5) + lane) << 5);
                g0 += ld_shared_f32(p);
                g1 += ld_shared_f32(p + 4);
                g2 += ld_shared_f32(p + 8);
                g3 += ld_shared_f32(p + 12);
                u0 += ld_shared_f32(p + 16);
                u1 += ld_shared_f32(p + 20);
                u2 += ld_shared_f32(p + 24);
                u3 += ld_shared_f32(p + 28);
                w += 1;
            }
            store_mma_subtile_swiglu(
                out_bf16,
                bias_u16,
                has_bias,
                inter_u32,
                nd_u32,
                cta_ch,
                cta_n,
                group_id,
                tid_in_grp,
                (g0, g1, g2, g3),
                (u0, u1, u2, u3),
            );
        }
    } else if bn_u32 == 16 {
        let my_off = red_sh_base + (((warp_id << 5) + lane) << 5);
        st_shared_v4_f32(my_off, gate_acc0.0, gate_acc0.1, gate_acc0.2, gate_acc0.3);
        st_shared_v4_f32(my_off + 16, up_acc0.0, up_acc0.1, up_acc0.2, up_acc0.3);
        syncthreads_ptx();
        if warp_id < 2 {
            let p0 = red_sh_base + (((warp_id << 5) + lane) << 5);
            let p1 = red_sh_base + ((((warp_id + 2) << 5) + lane) << 5);
            let g_sum = (
                ld_shared_f32(p0) + ld_shared_f32(p1),
                ld_shared_f32(p0 + 4) + ld_shared_f32(p1 + 4),
                ld_shared_f32(p0 + 8) + ld_shared_f32(p1 + 8),
                ld_shared_f32(p0 + 12) + ld_shared_f32(p1 + 12),
            );
            let u_sum = (
                ld_shared_f32(p0 + 16) + ld_shared_f32(p1 + 16),
                ld_shared_f32(p0 + 20) + ld_shared_f32(p1 + 20),
                ld_shared_f32(p0 + 24) + ld_shared_f32(p1 + 24),
                ld_shared_f32(p0 + 28) + ld_shared_f32(p1 + 28),
            );
            store_mma_subtile_swiglu(
                out_bf16,
                bias_u16,
                has_bias,
                inter_u32,
                nd_u32,
                cta_ch,
                cta_n + xn0,
                group_id,
                tid_in_grp,
                g_sum,
                u_sum,
            );
        }
    } else {
        store_mma_subtile_swiglu(
            out_bf16,
            bias_u16,
            has_bias,
            inter_u32,
            nd_u32,
            cta_ch,
            cta_n + xn0,
            group_id,
            tid_in_grp,
            gate_acc0,
            up_acc0,
        );
        if bn_u32 == 64 {
            store_mma_subtile_swiglu(
                out_bf16,
                bias_u16,
                has_bias,
                inter_u32,
                nd_u32,
                cta_ch,
                cta_n + xn1,
                group_id,
                tid_in_grp,
                gate_acc1,
                up_acc1,
            );
        }
    }
}

#[inline(always)]
unsafe fn execute_linear_8warp_stripe_mma_sm80(
    x_bf16: *const u16,
    w_sh_base: u32,
    x_sh_base: u32,
    tid: u32,
    lane: u32,
    w_row_base: u32,
    cta_n: u32,
    nd_u32: u32,
    k_stripe: u32,
    k_u32: u32,
    stripe_cols: u32,
    xn0: u32,
    u32_shift: u32,
    n_sub_chunks: u32,
    sub_cols_u16: u32,
    warp_sub_k_off: u32,
    ks_per_sub: u32,
    n_tiles: u32,
    acc0: &mut (f32, f32, f32, f32),
    acc1: &mut (f32, f32, f32, f32),
    acc2: &mut (f32, f32, f32, f32),
    acc3: &mut (f32, f32, f32, f32),
) {
    let ldm_w_row = w_row_base + (lane & 15);
    let ldm_w_col_add = (lane & 16) >> 2;
    let ldm_x_drv0 = xn0 + (lane & 7);
    let ldm_x_col_add = (lane & 8) >> 1;

    let mut sc = 0u32;
    while sc < n_sub_chunks {
        let sub_col_base = sc * sub_cols_u16;
        if sub_col_base >= stripe_cols {
            break;
        }
        if sc > 0 {
            syncthreads_ptx();
            stage_x_subchunk_smem_256(
                x_bf16,
                x_sh_base,
                tid,
                cta_n,
                nd_u32,
                k_stripe + sub_col_base,
                k_u32,
                u32_shift,
            );
            syncthreads_ptx();
        }
        let sub_rem_all = stripe_cols - sub_col_base;
        let sub_valid = if sub_rem_all < sub_cols_u16 {
            sub_rem_all
        } else {
            sub_cols_u16
        };
        if warp_sub_k_off < sub_valid {
            let w_rem = sub_valid - warp_sub_k_off;
            let n_ks = {
                let req = (w_rem + 15) >> 4;
                if req < ks_per_sub { req } else { ks_per_sub }
            };
            let w_u32_base = ((sub_col_base + warp_sub_k_off) >> 1) + ldm_w_col_add;
            let x_u32_base = (warp_sub_k_off >> 1) + ldm_x_col_add;

            let mut ks = 0u32;
            while ks < n_ks {
                let step8 = ks << 3;
                let (a0, a1, a2, a3) = ldmatrix_x4_shared_b16(w_sh_u32_byte_off(
                    w_sh_base,
                    ldm_w_row,
                    w_u32_base + step8,
                ));
                let x_col = x_u32_base + step8;
                let (b0_0, b0_1) = ldmatrix_x2_shared_b16(x_sh_u32_byte_off(
                    x_sh_base,
                    ldm_x_drv0,
                    x_col,
                    u32_shift,
                ));
                mma_m16n8k16_bf16_ptx(
                    &mut acc0.0, &mut acc0.1, &mut acc0.2, &mut acc0.3, a0, a1, a2, a3, b0_0, b0_1,
                );
                if n_tiles >= 2 {
                    let (b1_0, b1_1) = ldmatrix_x2_shared_b16(x_sh_u32_byte_off(
                        x_sh_base,
                        ldm_x_drv0 + 8,
                        x_col,
                        u32_shift,
                    ));
                    mma_m16n8k16_bf16_ptx(
                        &mut acc1.0, &mut acc1.1, &mut acc1.2, &mut acc1.3, a0, a1, a2, a3, b1_0, b1_1,
                    );
                }
                if n_tiles >= 4 {
                    let (b2_0, b2_1) = ldmatrix_x2_shared_b16(x_sh_u32_byte_off(
                        x_sh_base,
                        ldm_x_drv0 + 16,
                        x_col,
                        u32_shift,
                    ));
                    mma_m16n8k16_bf16_ptx(
                        &mut acc2.0, &mut acc2.1, &mut acc2.2, &mut acc2.3, a0, a1, a2, a3, b2_0, b2_1,
                    );
                    let (b3_0, b3_1) = ldmatrix_x2_shared_b16(x_sh_u32_byte_off(
                        x_sh_base,
                        ldm_x_drv0 + 24,
                        x_col,
                        u32_shift,
                    ));
                    mma_m16n8k16_bf16_ptx(
                        &mut acc3.0, &mut acc3.1, &mut acc3.2, &mut acc3.3, a0, a1, a2, a3, b3_0, b3_1,
                    );
                }
                ks += 1;
            }
        }
        sc += 1;
    }
}

#[inline(always)]
unsafe fn execute_swiglu_stripe_mma_sm80(
    x_bf16: *const u16,
    w_sh_base: u32,
    x_sh_base: u32,
    tid: u32,
    lane: u32,
    cta_n: u32,
    nd_u32: u32,
    k_stripe: u32,
    k_u32: u32,
    stripe_cols: u32,
    xn0: u32,
    xn1: u32,
    u32_shift: u32,
    n_sub_chunks: u32,
    sub_cols_u16: u32,
    warp_sub_k_off: u32,
    ks_per_sub: u32,
    has_second_n: bool,
    gate_acc0: &mut (f32, f32, f32, f32),
    up_acc0: &mut (f32, f32, f32, f32),
    gate_acc1: &mut (f32, f32, f32, f32),
    up_acc1: &mut (f32, f32, f32, f32),
) {
    let ldm_g_row = lane & 15;
    let ldm_u_row = 16 + ldm_g_row;
    let ldm_w_col_add = (lane & 16) >> 2;
    let ldm_x_drv0 = xn0 + (lane & 7);
    let ldm_x_drv1 = xn1 + (lane & 7);
    let ldm_x_col_add = (lane & 8) >> 1;

    let mut sc = 0u32;
    while sc < n_sub_chunks {
        let sub_col_base = sc * sub_cols_u16;
        if sub_col_base >= stripe_cols {
            break;
        }
        if sc > 0 {
            syncthreads_ptx();
            stage_x_subchunk_smem_128(
                x_bf16,
                x_sh_base,
                tid,
                cta_n,
                nd_u32,
                k_stripe + sub_col_base,
                k_u32,
                u32_shift,
            );
            syncthreads_ptx();
        }
        let sub_rem_all = stripe_cols - sub_col_base;
        let sub_valid = if sub_rem_all < sub_cols_u16 {
            sub_rem_all
        } else {
            sub_cols_u16
        };
        if warp_sub_k_off < sub_valid {
            let w_rem = sub_valid - warp_sub_k_off;
            let n_ks = {
                let req = (w_rem + 15) >> 4;
                if req < ks_per_sub { req } else { ks_per_sub }
            };
            let w_u32_base = ((sub_col_base + warp_sub_k_off) >> 1) + ldm_w_col_add;
            let x_u32_base = (warp_sub_k_off >> 1) + ldm_x_col_add;

            let mut ks = 0u32;
            while ks < n_ks {
                let step8 = ks << 3;
                let (ag0, ag1, ag2, ag3) = ldmatrix_x4_shared_b16(w_sh_u32_byte_off(
                    w_sh_base,
                    ldm_g_row,
                    w_u32_base + step8,
                ));
                let (au0, au1, au2, au3) = ldmatrix_x4_shared_b16(w_sh_u32_byte_off(
                    w_sh_base,
                    ldm_u_row,
                    w_u32_base + step8,
                ));
                let (b0_0, b0_1) = ldmatrix_x2_shared_b16(x_sh_u32_byte_off(
                    x_sh_base,
                    ldm_x_drv0,
                    x_u32_base + step8,
                    u32_shift,
                ));

                mma_m16n8k16_bf16_ptx(
                    &mut gate_acc0.0,
                    &mut gate_acc0.1,
                    &mut gate_acc0.2,
                    &mut gate_acc0.3,
                    ag0,
                    ag1,
                    ag2,
                    ag3,
                    b0_0,
                    b0_1,
                );
                mma_m16n8k16_bf16_ptx(
                    &mut up_acc0.0,
                    &mut up_acc0.1,
                    &mut up_acc0.2,
                    &mut up_acc0.3,
                    au0,
                    au1,
                    au2,
                    au3,
                    b0_0,
                    b0_1,
                );
                if has_second_n {
                    let (b1_0, b1_1) = ldmatrix_x2_shared_b16(x_sh_u32_byte_off(
                        x_sh_base,
                        ldm_x_drv1,
                        x_u32_base + step8,
                        u32_shift,
                    ));
                    mma_m16n8k16_bf16_ptx(
                        &mut gate_acc1.0,
                        &mut gate_acc1.1,
                        &mut gate_acc1.2,
                        &mut gate_acc1.3,
                        ag0,
                        ag1,
                        ag2,
                        ag3,
                        b1_0,
                        b1_1,
                    );
                    mma_m16n8k16_bf16_ptx(
                        &mut up_acc1.0,
                        &mut up_acc1.1,
                        &mut up_acc1.2,
                        &mut up_acc1.3,
                        au0,
                        au1,
                        au2,
                        au3,
                        b1_0,
                        b1_1,
                    );
                }
                ks += 1;
            }
        }
        sc += 1;
    }
}

/// Hardware `SM 8.0+` `BM = 64, blockDim = 256` (`8` warps) zero-scratch on-chip GEMM for `cb10`/`cb11` (`38,912 B` `.shared`, `2` CTAs = `16` warps/SM).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_mma_gemm_sm80_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift) = select_bn_gear_4way(num_drives);
    let tiles_m = (((m_rows as u64) + 63) >> 6) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    // 2,048 B (cb) + 32,768 B (w_smem 64x256) + 4,096 B (x_smem) = 38,912 B exact!
    let sh_base: u32;
    asm!(
        "{{\n\t.reg .u64 %rd_sh;\n\t.shared .align 16 .b8 __cb10_mma_smem[38912];\n\tmov.u64 %rd_sh, __cb10_mma_smem;\n\tcvt.u32.u64 {out}, %rd_sh;\n\t}}",
        out = out(reg32) sh_base,
        options(nostack, nomem, pure)
    );
    let cb_sh = sh_base;
    let w_sh = sh_base + 2048;
    let x_sh = sh_base + 34816;

    let tid = _thread_idx_x() as u32;
    let is_cb11 = scheme_bits == 11;
    let cb_cap: u32 = if is_cb11 { 1024 } else { 512 };
    let mut ci = tid;
    while ci < cb_cap {
        st_shared_u16(cb_sh + (ci << 1), (*mag_codebook_u16.add(ci as usize)) & 0x7FFF);
        ci += 256;
    }
    syncthreads_ptx();

    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = (num_steps as usize) * step_words;

    let cta_m = block_m * 64;
    let cta_n = block_n * bn_u32;
    let warp_id = tid >> 5; // 0..7
    let lane = tid & 31;

    // 4-lane/row cooperative CSR tail scatter strictly within each warp's 8 unpacked rows!
    let t_row = tid >> 2; // 0..63
    let t_sub = tid & 3;
    let t_gr = cta_m + t_row;
    let (mut my_t_base, my_t_end) = if t_gr < m_rows {
        (*tail_row_ptr.add(t_gr as usize), *tail_row_ptr.add((t_gr + 1) as usize))
    } else {
        (0u32, 0u32)
    };

    let m_grp = warp_id >> 1; // 0..3 -> rows 0..15, 16..31, 32..47, 48..63
    let n_half = warp_id & 1; // 0..1
    let w_row_base = m_grp << 4;
    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    let (xn0, u32_shift, n_sub_chunks, sub_cols_u16, warp_sub_k_off, ks_per_sub, n_tiles) =
        linear_8warp_gear_params(bn_u32, n_half);

    let mut acc0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc2 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc3 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let mut s = 0u32;
    while s < num_steps {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);
        let s_off = (s as usize) * step_words;

        let mut r_off = 0u32;
        while r_off < 8 {
            let r_local = (warp_id << 3) + r_off;
            let gr = cta_m + r_local;
            let dst_sh = w_sh_u32_byte_off(w_sh, r_local, lane << 2);
            if gr < m_rows && col_lo_w < k_cols {
                let sb = packed_stripes_u32.add((gr as usize) * row_stride + s_off);
                let (p0, p1, p2, p3) =
                    unpack_cb10_lane8_u16x2(sb, lane, cb_sh, is_cb11, col_lo_w, k_cols);
                st_shared_v4_u32(dst_sh, p0, p1, p2, p3);
            } else {
                st_shared_v4_u32(dst_sh, 0, 0, 0, 0);
            }
            r_off += 1;
        }
        warp_sync_ptx();

        let k_hi = if k_stripe + 256 < k_cols { k_stripe + 256 } else { k_cols };
        if my_t_base < my_t_end {
            scatter_tail_stripe_grouped::<4>(
                tail_col_ptr,
                tail_cols_is_u16,
                tail_val_u16,
                w_sh,
                t_row,
                t_sub,
                &mut my_t_base,
                my_t_end,
                k_stripe,
                k_hi,
            );
        }
        stage_x_subchunk_smem_256(
            x_bf16, x_sh, tid, cta_n, num_drives, k_stripe, k_cols, u32_shift,
        );
        syncthreads_ptx();

        let rem_cols = if k_stripe < k_cols { k_cols - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        execute_linear_8warp_stripe_mma_sm80(
            x_bf16,
            w_sh,
            x_sh,
            tid,
            lane,
            w_row_base,
            cta_n,
            num_drives,
            k_stripe,
            k_cols,
            stripe_cols,
            xn0,
            u32_shift,
            n_sub_chunks,
            sub_cols_u16,
            warp_sub_k_off,
            ks_per_sub,
            n_tiles,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );
        syncthreads_ptx();
        s += 1;
    }

    finish_linear_8warp_epilogue(
        bn_u32,
        w_sh,
        out_bf16,
        bias_u16,
        has_bias,
        m_rows,
        num_drives,
        cta_m + w_row_base,
        cta_n,
        warp_id,
        n_half,
        lane,
        group_id,
        tid_in_grp,
        xn0,
        n_tiles,
        acc0,
        acc1,
        acc2,
        acc3,
    );
}

/// Hardware `SM 8.0+` `BM = 64, blockDim = 256` (`8` warps) zero-scratch on-chip GEMM for `12-bit` `cb12` (`45,056 B` `.shared`, `2` CTAs = `16` warps/SM).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_mma_gemm_sm80_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    m_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    has_bias: u32,
) {
    if m_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift) = select_bn_gear_4way(num_drives);
    let tiles_m = (((m_rows as u64) + 63) >> 6) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    // 8,192 B (cb) + 32,768 B (w_smem 64x256) + 4,096 B (x_smem) = 45,056 B exact (< 47 KiB static limit, 2 CTAs/SM)!
    let sh_base: u32;
    asm!(
        "{{\n\t.reg .u64 %rd_sh;\n\t.shared .align 16 .b8 __cb12_mma_smem[45056];\n\tmov.u64 %rd_sh, __cb12_mma_smem;\n\tcvt.u32.u64 {out}, %rd_sh;\n\t}}",
        out = out(reg32) sh_base,
        options(nostack, nomem, pure)
    );
    let cb_sh = sh_base;
    let w_sh = sh_base + 8192;
    let x_sh = sh_base + 40960;

    let tid = _thread_idx_x() as u32;
    let mut ci = tid;
    while ci < 4096 {
        st_shared_u16(cb_sh + (ci << 1), *codebook_u16.add(ci as usize));
        ci += 256;
    }
    syncthreads_ptx();

    let row_stride = (num_steps as usize) * 96;

    let cta_m = block_m * 64;
    let cta_n = block_n * bn_u32;
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let t_row = tid >> 2;
    let t_sub = tid & 3;
    let t_gr = cta_m + t_row;
    let (mut my_t_base, my_t_end) = if t_gr < m_rows {
        (*tail_row_ptr.add(t_gr as usize), *tail_row_ptr.add((t_gr + 1) as usize))
    } else {
        (0u32, 0u32)
    };

    let m_grp = warp_id >> 1;
    let n_half = warp_id & 1;
    let w_row_base = m_grp << 4;
    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    let (xn0, u32_shift, n_sub_chunks, sub_cols_u16, warp_sub_k_off, ks_per_sub, n_tiles) =
        linear_8warp_gear_params(bn_u32, n_half);

    let mut acc0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc2 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut acc3 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let mut s = 0u32;
    while s < num_steps {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);
        let s_off = (s as usize) * 96;

        let mut r_off = 0u32;
        while r_off < 8 {
            let r_local = (warp_id << 3) + r_off;
            let gr = cta_m + r_local;
            let dst_sh = w_sh_u32_byte_off(w_sh, r_local, lane << 2);
            if gr < m_rows && col_lo_w < k_cols {
                let sb = packed_stripes_u32.add((gr as usize) * row_stride + s_off);
                let (p0, p1, p2, p3) =
                    unpack_cb12_lane8_u16x2(sb, lane, cb_sh, col_lo_w, k_cols);
                st_shared_v4_u32(dst_sh, p0, p1, p2, p3);
            } else {
                st_shared_v4_u32(dst_sh, 0, 0, 0, 0);
            }
            r_off += 1;
        }
        warp_sync_ptx();

        let k_hi = if k_stripe + 256 < k_cols { k_stripe + 256 } else { k_cols };
        if my_t_base < my_t_end {
            scatter_tail_stripe_grouped::<4>(
                tail_col_u32 as *const u8,
                0,
                tail_val_u16,
                w_sh,
                t_row,
                t_sub,
                &mut my_t_base,
                my_t_end,
                k_stripe,
                k_hi,
            );
        }
        stage_x_subchunk_smem_256(
            x_bf16, x_sh, tid, cta_n, num_drives, k_stripe, k_cols, u32_shift,
        );
        syncthreads_ptx();

        let rem_cols = if k_stripe < k_cols { k_cols - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        execute_linear_8warp_stripe_mma_sm80(
            x_bf16,
            w_sh,
            x_sh,
            tid,
            lane,
            w_row_base,
            cta_n,
            num_drives,
            k_stripe,
            k_cols,
            stripe_cols,
            xn0,
            u32_shift,
            n_sub_chunks,
            sub_cols_u16,
            warp_sub_k_off,
            ks_per_sub,
            n_tiles,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );
        syncthreads_ptx();
        s += 1;
    }

    finish_linear_8warp_epilogue(
        bn_u32,
        w_sh,
        out_bf16,
        bias_u16,
        has_bias,
        m_rows,
        num_drives,
        cta_m + w_row_base,
        cta_n,
        warp_id,
        n_half,
        lane,
        group_id,
        tid_in_grp,
        xn0,
        n_tiles,
        acc0,
        acc1,
        acc2,
        acc3,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb10_gated_mlp_mma_sm80_ptx(
    mag_codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_ptr: *const u8,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    inter_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    scheme_bits: u32,
    tail_cols_is_u16: u32,
    has_bias: u32,
) {
    if inter_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift) = select_bn_gear_4way(num_drives);
    let tiles_m = (((inter_rows as u64) + 15) >> 4) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    let sh_base: u32;
    asm!(
        "{{\n\t.reg .u64 %rd_sh;\n\t.shared .align 16 .b8 __cb10_gmma_smem[22528];\n\tmov.u64 %rd_sh, __cb10_gmma_smem;\n\tcvt.u32.u64 {out}, %rd_sh;\n\t}}",
        out = out(reg32) sh_base,
        options(nostack, nomem, pure)
    );
    let cb_sh = sh_base;
    let w_sh = sh_base + 2048;
    let x_sh = sh_base + 18432;

    let tid = _thread_idx_x() as u32;
    let is_cb11 = scheme_bits == 11;
    let cb_cap: u32 = if is_cb11 { 1024 } else { 512 };
    let mut ci = tid;
    while ci < cb_cap {
        st_shared_u16(cb_sh + (ci << 1), (*mag_codebook_u16.add(ci as usize)) & 0x7FFF);
        ci += 128;
    }
    syncthreads_ptx();

    let step_words: usize = if is_cb11 { 88 } else { 80 };
    let row_stride = (num_steps as usize) * step_words;

    let cta_ch = block_m * 16;
    let cta_n = block_n * bn_u32;
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let t_row = tid >> 2;
    let t_sub = tid & 3;
    let (my_valid, my_gr) = if t_row < 16 {
        let ch = cta_ch + t_row;
        (ch < inter_rows, ch)
    } else {
        let ch = cta_ch + (t_row - 16);
        (ch < inter_rows, inter_rows + ch)
    };
    let (mut my_t_base, my_t_end) = if my_valid {
        (*tail_row_ptr.add(my_gr as usize), *tail_row_ptr.add((my_gr + 1) as usize))
    } else {
        (0u32, 0u32)
    };

    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    let (xn0, u32_shift, n_sub_chunks, sub_cols_u16, warp_sub_k_off, ks_per_sub, has_second_n) =
        mlp_4warp_gear_params(bn_u32, warp_id);
    let xn1 = xn0 + 8;

    let mut gate_acc0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut up_acc0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut gate_acc1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut up_acc1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let mut s = 0u32;
    while s < num_steps {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);
        let s_off = (s as usize) * step_words;

        let mut r_off = 0u32;
        while r_off < 8 {
            let r_local = (warp_id << 3) + r_off;
            let (ch_ok, gr) = if r_local < 16 {
                let ch = cta_ch + r_local;
                (ch < inter_rows, ch)
            } else {
                let ch = cta_ch + (r_local - 16);
                (ch < inter_rows, inter_rows + ch)
            };
            let dst_sh = w_sh_u32_byte_off(w_sh, r_local, lane << 2);
            if ch_ok && col_lo_w < k_cols {
                let sb = packed_stripes_u32.add((gr as usize) * row_stride + s_off);
                let (p0, p1, p2, p3) =
                    unpack_cb10_lane8_u16x2(sb, lane, cb_sh, is_cb11, col_lo_w, k_cols);
                st_shared_v4_u32(dst_sh, p0, p1, p2, p3);
            } else {
                st_shared_v4_u32(dst_sh, 0, 0, 0, 0);
            }
            r_off += 1;
        }
        warp_sync_ptx();

        let k_hi = if k_stripe + 256 < k_cols { k_stripe + 256 } else { k_cols };
        if my_t_base < my_t_end {
            scatter_tail_stripe_grouped::<4>(
                tail_col_ptr,
                tail_cols_is_u16,
                tail_val_u16,
                w_sh,
                t_row,
                t_sub,
                &mut my_t_base,
                my_t_end,
                k_stripe,
                k_hi,
            );
        }
        stage_x_subchunk_smem_128(
            x_bf16, x_sh, tid, cta_n, num_drives, k_stripe, k_cols, u32_shift,
        );
        syncthreads_ptx();

        let rem_cols = if k_stripe < k_cols { k_cols - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        execute_swiglu_stripe_mma_sm80(
            x_bf16,
            w_sh,
            x_sh,
            tid,
            lane,
            cta_n,
            num_drives,
            k_stripe,
            k_cols,
            stripe_cols,
            xn0,
            xn1,
            u32_shift,
            n_sub_chunks,
            sub_cols_u16,
            warp_sub_k_off,
            ks_per_sub,
            has_second_n,
            &mut gate_acc0,
            &mut up_acc0,
            &mut gate_acc1,
            &mut up_acc1,
        );
        syncthreads_ptx();
        s += 1;
    }

    finish_swiglu_4gear_epilogue(
        bn_u32, w_sh, out_bf16, bias_u16, has_bias, inter_rows, num_drives, cta_ch, cta_n, warp_id,
        lane, group_id, tid_in_grp, xn0, xn1, gate_acc0, up_acc0, gate_acc1, up_acc1,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn cb12_gated_mlp_mma_sm80_ptx(
    codebook_u16: *const u16,
    packed_stripes_u32: *const u32,
    tail_row_ptr: *const u32,
    tail_col_u32: *const u32,
    tail_val_u16: *const u16,
    bias_u16: *const u16,
    x_bf16: *const u16,
    out_bf16: *mut u16,
    inter_rows: u32,
    k_cols: u32,
    num_steps: u32,
    num_drives: u32,
    has_bias: u32,
) {
    if inter_rows == 0 || k_cols == 0 || num_drives == 0 {
        return;
    }
    let (bn_u32, bn_shift) = select_bn_gear_4way(num_drives);
    let tiles_m = (((inter_rows as u64) + 15) >> 4) as u32;
    let tiles_n = (((num_drives as u64) + (bn_u32 as u64) - 1) >> bn_shift) as u32;
    if tiles_m == 0 || tiles_n == 0 {
        return;
    }
    let (block_m, block_n) = resolve_tile_mn_swizzled(tiles_m, tiles_n);
    if block_m >= tiles_m || block_n >= tiles_n {
        return;
    }

    let sh_base: u32;
    asm!(
        "{{\n\t.reg .u64 %rd_sh;\n\t.shared .align 16 .b8 __cb12_gmma_smem[28672];\n\tmov.u64 %rd_sh, __cb12_gmma_smem;\n\tcvt.u32.u64 {out}, %rd_sh;\n\t}}",
        out = out(reg32) sh_base,
        options(nostack, nomem, pure)
    );
    let cb_sh = sh_base;
    let w_sh = sh_base + 8192;
    let x_sh = sh_base + 24576;

    let tid = _thread_idx_x() as u32;
    let mut ci = tid;
    while ci < 4096 {
        st_shared_u16(cb_sh + (ci << 1), *codebook_u16.add(ci as usize));
        ci += 128;
    }
    syncthreads_ptx();

    let row_stride = (num_steps as usize) * 96;

    let cta_ch = block_m * 16;
    let cta_n = block_n * bn_u32;
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let t_row = tid >> 2;
    let t_sub = tid & 3;
    let (my_valid, my_gr) = if t_row < 16 {
        let ch = cta_ch + t_row;
        (ch < inter_rows, ch)
    } else {
        let ch = cta_ch + (t_row - 16);
        (ch < inter_rows, inter_rows + ch)
    };
    let (mut my_t_base, my_t_end) = if my_valid {
        (*tail_row_ptr.add(my_gr as usize), *tail_row_ptr.add((my_gr + 1) as usize))
    } else {
        (0u32, 0u32)
    };

    let group_id = lane >> 2;
    let tid_in_grp = lane & 3;
    let (xn0, u32_shift, n_sub_chunks, sub_cols_u16, warp_sub_k_off, ks_per_sub, has_second_n) =
        mlp_4warp_gear_params(bn_u32, warp_id);
    let xn1 = xn0 + 8;

    let mut gate_acc0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut up_acc0 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut gate_acc1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut up_acc1 = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let mut s = 0u32;
    while s < num_steps {
        let k_stripe = s << 8;
        let col_lo_w = k_stripe + (lane << 3);
        let s_off = (s as usize) * 96;

        let mut r_off = 0u32;
        while r_off < 8 {
            let r_local = (warp_id << 3) + r_off;
            let (ch_ok, gr) = if r_local < 16 {
                let ch = cta_ch + r_local;
                (ch < inter_rows, ch)
            } else {
                let ch = cta_ch + (r_local - 16);
                (ch < inter_rows, inter_rows + ch)
            };
            let dst_sh = w_sh_u32_byte_off(w_sh, r_local, lane << 2);
            if ch_ok && col_lo_w < k_cols {
                let sb = packed_stripes_u32.add((gr as usize) * row_stride + s_off);
                let (p0, p1, p2, p3) =
                    unpack_cb12_lane8_u16x2(sb, lane, cb_sh, col_lo_w, k_cols);
                st_shared_v4_u32(dst_sh, p0, p1, p2, p3);
            } else {
                st_shared_v4_u32(dst_sh, 0, 0, 0, 0);
            }
            r_off += 1;
        }
        warp_sync_ptx();

        let k_hi = if k_stripe + 256 < k_cols { k_stripe + 256 } else { k_cols };
        if my_t_base < my_t_end {
            scatter_tail_stripe_grouped::<4>(
                tail_col_u32 as *const u8,
                0,
                tail_val_u16,
                w_sh,
                t_row,
                t_sub,
                &mut my_t_base,
                my_t_end,
                k_stripe,
                k_hi,
            );
        }
        stage_x_subchunk_smem_128(
            x_bf16, x_sh, tid, cta_n, num_drives, k_stripe, k_cols, u32_shift,
        );
        syncthreads_ptx();

        let rem_cols = if k_stripe < k_cols { k_cols - k_stripe } else { 0 };
        let stripe_cols = if rem_cols < 256 { rem_cols } else { 256 };
        execute_swiglu_stripe_mma_sm80(
            x_bf16,
            w_sh,
            x_sh,
            tid,
            lane,
            cta_n,
            num_drives,
            k_stripe,
            k_cols,
            stripe_cols,
            xn0,
            xn1,
            u32_shift,
            n_sub_chunks,
            sub_cols_u16,
            warp_sub_k_off,
            ks_per_sub,
            has_second_n,
            &mut gate_acc0,
            &mut up_acc0,
            &mut gate_acc1,
            &mut up_acc1,
        );
        syncthreads_ptx();
        s += 1;
    }

    finish_swiglu_4gear_epilogue(
        bn_u32, w_sh, out_bf16, bias_u16, has_bias, inter_rows, num_drives, cta_ch, cta_n, warp_id,
        lane, group_id, tid_in_grp, xn0, xn1, gate_acc0, up_acc0, gate_acc1, up_acc1,
    );
}
