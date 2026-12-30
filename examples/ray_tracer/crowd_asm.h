// Hand-written x86-64 AVX-512 16-wide BVH crowd traversal + SIMD shading &
// dynamic work-stealing scheduler for Goose.
//
// Highlights:
// - Hand-written x86-64 AVX-512 `goose_crowd_advance_avx512`: walks up to 240
//   interleaved rays one BVH step at a time with `prefetcht0` LEAD turns ahead
//   on contiguous 448-byte (7 cache lines) `BvhNode`s and 256-byte `BallGeom`s.
// - Fused `goose_crowd_cast`: AVX-512 enter, meet_ball + 64-byte SIMD line_up
//   + advance loop, and 2-pass branchless leave that prefetches `BallNums` and
//   pre-warms `world.surfaces[thing]` before shading.
// - `goose_paths_strike16`: AVX-512 16-wide shading using in-register 16x16
//   ZMM transpose of 64-byte `Surface`s (zero stack gathers, zero store-to-load
//   forwarding stalls, true hardware FMA).
// - Lock-free atomic work-stealing schedulers for both rendering (64-px tiles)
//   and parallel BVH subtree planning.

#ifndef GOOSE_CROWD_ASM_H
#define GOOSE_CROWD_ASM_H

#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
#include <immintrin.h>
#endif

_Static_assert(sizeof(BvhNode_g) == 448, "BvhNode must be 448 bytes (7 cache lines)");
_Static_assert(offsetof(BvhNode_g, links_g) == 384, "BvhNode.links must start at offset 384");
_Static_assert(sizeof(BallGeom_g) == 256, "BallGeom must be 256 bytes (4 cache lines)");
_Static_assert(sizeof(BallNums_g) == 64, "BallNums must be 64 bytes (1 cache line)");
_Static_assert(sizeof(Surface_g) == 64, "Surface must be 64 bytes (1 cache line)");
_Static_assert(sizeof(Walker_g) == 1344, "Walker must be 1344 bytes (21 cache lines)");

#ifndef GOOSE_CROWD_LEAD
#define GOOSE_CROWD_LEAD 5
#endif

#define GOOSE_STR1(x) #x
#define GOOSE_STR(x) GOOSE_STR1(x)

#if defined(__x86_64__) && !defined(__TINYC__)

extern void goose_crowd_advance_avx512(
    const uint8_t *order,
    uint64_t turns,
    Walker_g *walkers,
    uint8_t (*queues)[256],
    const BvhNode_g *nodes,
    uint64_t nodes_len,
    const BallGeom_g *balls,
    uint64_t balls_len,
    uint64_t enough
);

__asm__(
".text\n"
".p2align 6\n"
".globl goose_crowd_advance_avx512\n"
".type goose_crowd_advance_avx512, @function\n"
"goose_crowd_advance_avx512:\n"
".intel_syntax noprefix\n"
// Save callee-saved GPRs in System V AMD64 128-byte red zone (leaf function).
"    mov [rsp - 8],  rbx\n"
"    mov [rsp - 16], rbp\n"
"    mov [rsp - 24], r12\n"
"    mov [rsp - 32], r13\n"
"    mov [rsp - 40], r14\n"
"    mov [rsp - 48], r15\n"
// r12 = balls base pointer (kept in register across all turns).
"    mov r12, [rsp + 8]\n"
// r9 = nodes_len * 8 (node links are node_idx * 8, so link < r9 checks bounds).
"    shl r9, 3\n"
// rsi = order + turns
"    add rsi, rdi\n"
// r10d = 7 (LINK_NOTHING)
"    mov r10d, 7\n"
// zmm15 = GRAZE (0x2f946f1f = 0.3 * 3e-5 * 3e-5)
"    mov eax, 0x2f946f1f\n"
"    vpbroadcastd zmm15, eax\n"
// zmm14 = 0.0f
"    vpxord zmm14, zmm14, zmm14\n"
// zmm16 = DEAD (0xffffffff)
"    vpternlogd zmm16, zmm16, zmm16, 0xff\n"
// zmm13 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
"    mov rax, 0x0e0c0a0806040200\n"
"    vmovq xmm0, rax\n"
"    mov rax, 0x1e1c1a1816141210\n"
"    vmovq xmm1, rax\n"
"    vpunpcklqdq xmm0, xmm0, xmm1\n"
"    vpmovzxbd zmm13, xmm0\n"
"    jmp .Lgc_next\n"

// ---- Prefetch LEAD turns ahead ----
".p2align 4\n"
".Lgc_ahead:\n"
"    movzx eax, byte ptr [rdi + " GOOSE_STR(GOOSE_CROWD_LEAD) "]\n"
"    imul eax, eax, 1344\n"
"    mov eax, dword ptr [rdx + rax + 52]\n"
"    test al, 7\n"
"    jnz .Lgc_ahead_rows\n"
// Contiguous 448-byte BvhNode: (link >> 3) * 448 == link * 56 (since link & 7 == 0).
"    imul rax, rax, 56\n"
"    add rax, r8\n"
"    prefetcht0 [rax]\n"
"    prefetcht0 [rax + 64]\n"
"    prefetcht0 [rax + 128]\n"
"    prefetcht0 [rax + 192]\n"
"    prefetcht0 [rax + 256]\n"
"    prefetcht0 [rax + 320]\n"
"    prefetcht0 [rax + 384]\n"

// ---- Current turn: node traversal falls straight through ----
".Lgc_turn:\n"
"    movzx r13d, byte ptr [rdi]\n"
"    inc rdi\n"
"    imul ebx, r13d, 1344\n"
"    add rbx, rdx\n"
"    mov r11d, dword ptr [rbx + 52]\n"
"    mov ebp, dword ptr [rbx + 56]\n"
"    vpbroadcastd zmm12, dword ptr [rbx + 48]\n"
"    cmp rbp, 16\n"
"    jae .Lgc_next\n"
"    test r11b, 7\n"
"    jnz .Lgc_leaf\n"
"    cmp r11, r9\n"
"    jae .Lgc_next\n"
"    imul rax, r11, 56\n"
"    add rax, r8\n"

// ---- 16-wide AABB slab test (z, y, x) ----
"    vpbroadcastd zmm1, dword ptr [rbx + 8]\n"
"    vpbroadcastd zmm5, dword ptr [rbx + 20]\n"
"    vmovups zmm4, [rax + 128]\n"
"    vfmsub213ps zmm4, zmm1, zmm5\n"
"    vfmsub132ps zmm1, zmm5, [rax + 320]\n"
"    vminps zmm0, zmm4, zmm1\n"
"    vmaxps zmm1, zmm4, zmm1\n"
"    vpbroadcastd zmm3, dword ptr [rbx + 4]\n"
"    vpbroadcastd zmm5, dword ptr [rbx + 16]\n"
"    vmovups zmm4, [rax + 64]\n"
"    vfmsub213ps zmm4, zmm3, zmm5\n"
"    vfmsub132ps zmm3, zmm5, [rax + 256]\n"
"    vminps zmm2, zmm4, zmm3\n"
"    vmaxps zmm3, zmm4, zmm3\n"
"    vmaxps zmm0, zmm2, zmm0\n"
"    vminps zmm1, zmm3, zmm1\n"
"    vpbroadcastd zmm3, dword ptr [rbx]\n"
"    vpbroadcastd zmm5, dword ptr [rbx + 12]\n"
"    vmovups zmm4, [rax]\n"
"    vfmsub213ps zmm4, zmm3, zmm5\n"
"    vfmsub132ps zmm3, zmm5, [rax + 192]\n"
"    vminps zmm2, zmm4, zmm3\n"
"    vmaxps zmm3, zmm4, zmm3\n"
"    vmaxps zmm0, zmm2, zmm0\n"
"    vminps zmm1, zmm3, zmm1\n"
"    vmaxps zmm0, zmm0, zmm14\n"
"    vminps zmm1, zmm1, zmm12\n"
"    vcmpnltps k1, zmm0, zmm1\n"
"    vpblendmd zmm0{k1}, zmm0, zmm16\n"
"    kmovq r14, k1\n"
"    mov eax, ebp\n"
"    shl eax, 6\n"
"    vmovups [rbx + rax + 256], zmm0\n"
"    mov dword ptr [rbx + rbp*4 + 76], r11d\n"
"    cmp r14, 0xffff\n"
"    adc rbp, 0\n"

// ---- Pop nearest live child from frame rbp ----
".Lgc_pop:\n"
"    rorx r15, rbp, 58\n"
"    add r15, rbx\n"
"    vmovups zmm0, [r15 + 192]\n"
"    vcmpltps k1, zmm0, zmm12\n"
"    kmovq r14, k1\n"
"    popcnt r14, r14\n"
"    vshufi64x2 zmm1, zmm0, zmm0, 0x4e\n"
"    vpminud zmm1, zmm0, zmm1\n"
"    vshufi64x2 zmm2, zmm1, zmm1, 0xb1\n"
"    vpminud zmm1, zmm1, zmm2\n"
"    vpshufd zmm2, zmm1, 0x4e\n"
"    vpminud zmm1, zmm1, zmm2\n"
"    vpshufd zmm2, zmm1, 0xb1\n"
"    vpminud zmm1, zmm1, zmm2\n"
"    vpcmpeqd k2, zmm1, zmm0\n"
"    kmovq rax, k2\n"
"    tzcnt rax, rax\n"
"    mov r11d, dword ptr [rbx + rbp*4 + 72]\n"
"    cmp r11, r9\n"
"    jae .Lgc_next\n"
"    vmovd dword ptr [rbx + 64], xmm1\n"
"    mov dword ptr [r15 + rax*4 + 192], 0xffffffff\n"
"    lea r15d, [r11 + r11]\n"
"    add r15d, eax\n"
"    mov dword ptr [rbx + 68], r15d\n"
"    imul r11, r11, 56\n"
"    add r11, r8\n"
"    mov r11d, dword ptr [r11 + rax*4 + 384]\n"
"    cmp r14, 2\n"
"    sbb rbp, 0\n"
"    adc rbp, 0\n"
"    mov dword ptr [rbx + 56], ebp\n"
"    cmp r14, 0\n"
"    cmove r11, r10\n"
"    mov dword ptr [rbx + 52], r11d\n"
"    and r11d, 7\n"
"    shl r11d, 8\n"
"    add r11, rcx\n"
"    movzx eax, byte ptr [r11 + 255]\n"
"    mov byte ptr [r11 + rax], r13b\n"
"    inc eax\n"
"    mov byte ptr [r11 + 255], al\n"

// ---- Loop footer ----
".Lgc_next:\n"
"    cmp rdi, rsi\n"
"    jb .Lgc_ahead\n"
"    mov rbx, [rsp - 8]\n"
"    mov rbp, [rsp - 16]\n"
"    mov r12, [rsp - 24]\n"
"    mov r13, [rsp - 32]\n"
"    mov r14, [rsp - 40]\n"
"    mov r15, [rsp - 48]\n"
"    vzeroupper\n"
"    ret\n"

// ---- Prefetch 1..4 BallGeom rows (256 B = 4 cache lines each) ----
".p2align 4\n"
".Lgc_ahead_rows:\n"
"    mov ebp, eax\n"
"    and ebp, 7\n"
"    cmp rbp, 4\n"
"    ja .Lgc_turn\n"
"    shr eax, 3\n"
"    shl rax, 8\n"
"    add rax, r12\n"
"    prefetcht0 [rax]\n"
"    prefetcht0 [rax + 64]\n"
"    prefetcht0 [rax + 128]\n"
"    prefetcht0 [rax + 192]\n"
"    cmp rbp, 2\n"
"    jb .Lgc_turn\n"
"    prefetcht0 [rax + 256]\n"
"    prefetcht0 [rax + 320]\n"
"    prefetcht0 [rax + 384]\n"
"    prefetcht0 [rax + 448]\n"
"    je .Lgc_turn\n"
"    prefetcht0 [rax + 512]\n"
"    prefetcht0 [rax + 576]\n"
"    prefetcht0 [rax + 640]\n"
"    prefetcht0 [rax + 704]\n"
"    cmp rbp, 4\n"
"    jb .Lgc_turn\n"
"    prefetcht0 [rax + 768]\n"
"    prefetcht0 [rax + 832]\n"
"    prefetcht0 [rax + 896]\n"
"    prefetcht0 [rax + 960]\n"
"    jmp .Lgc_turn\n"

// ---- Non-node link dispatch ----
".p2align 4\n"
".Lgc_leaf:\n"
"    mov r14d, r11d\n"
"    and r14d, 7\n"
"    cmp r14, 5\n"
"    jb .Lgc_rows\n"
"    je .Lgc_block\n"
"    cmp r14, 7\n"
"    jne .Lgc_next\n"
"    cmp rbp, 0\n"
"    je .Lgc_next\n"
"    jmp .Lgc_pop\n"

".Lgc_block:\n"
"    vpbroadcastd zmm12, dword ptr [rbx + 64]\n"
"    mov dword ptr [rbx + 60], r11d\n"
".Lgc_stop:\n"
"    vmovd eax, xmm12\n"
"    mov dword ptr [rbx + 48], eax\n"
"    cmp rax, qword ptr [rsp + 24]\n"
"    jb .Lgc_next\n"
"    jmp .Lgc_pop\n"

// ---- 16-wide sphere row intersection ----
".p2align 4\n"
".Lgc_rows:\n"
"    shr r11, 3\n"
"    lea rax, [r11 + r14]\n"
"    cmp rax, qword ptr [rsp + 16]\n"
"    ja .Lgc_next\n"
"    mov rax, r11\n"
"    shl rax, 8\n"
"    add rax, r12\n"
"    shl r11, 5\n"
"    vpbroadcastd zmm5,  dword ptr [rbx + 24]\n"
"    vpbroadcastd zmm6,  dword ptr [rbx + 28]\n"
"    vpbroadcastd zmm7,  dword ptr [rbx + 32]\n"
"    vpbroadcastd zmm8,  dword ptr [rbx + 36]\n"
"    vpbroadcastd zmm9,  dword ptr [rbx + 40]\n"
"    vpbroadcastd zmm10, dword ptr [rbx + 44]\n"
"    vpbroadcastd zmm11, dword ptr [rbx + 60]\n"

".Lgc_row:\n"
"    vmovups zmm0, [rax]\n"
"    vmovups zmm1, [rax + 64]\n"
"    vmovups zmm2, [rax + 128]\n"
"    vmovups zmm4, [rax + 192]\n"
"    vsubps zmm0, zmm0, zmm5\n"
"    vsubps zmm1, zmm1, zmm6\n"
"    vsubps zmm2, zmm2, zmm7\n"
"    vmulps zmm3, zmm0, zmm8\n"
"    vfmadd231ps zmm3, zmm1, zmm9\n"
"    vfmadd231ps zmm3, zmm2, zmm10\n"
"    vfmsub231ps zmm0, zmm8, zmm3\n"
"    vfmsub231ps zmm1, zmm9, zmm3\n"
"    vfmsub231ps zmm2, zmm10, zmm3\n"
"    vmulps zmm4, zmm4, zmm4\n"
"    vfnmadd231ps zmm4, zmm0, zmm0\n"
"    vfnmadd231ps zmm4, zmm1, zmm1\n"
"    vfnmadd231ps zmm4, zmm2, zmm2\n"
"    vsqrtps zmm1, zmm4\n"
"    vcmpltps k4, zmm15, zmm4\n"
"    vsubps zmm0, zmm3, zmm1\n"
"    vaddps zmm1, zmm3, zmm1\n"
"    vmaxps zmm0, zmm0, zmm14\n"
"    vminps zmm1, zmm1, zmm12\n"
"    vcmpltps k1, zmm0, zmm1\n"
"    kandw k1, k4, k1\n"
"    vpbroadcastd zmm2, r11d\n"
"    vpaddd zmm2, zmm2, zmm13\n"
"    vpblendmd zmm12{k1}, zmm12, zmm0\n"
"    vpblendmd zmm11{k1}, zmm11, zmm2\n"
"    add r11, 32\n"
"    add rax, 256\n"
"    dec r14\n"
"    jnz .Lgc_row\n"

// ---- Horizontal minimum across 16 lanes (END + matching CAUSE) ----
"    vshufi64x2 zmm0, zmm12, zmm12, 0x4e\n"
"    vshufi64x2 zmm1, zmm11, zmm11, 0x4e\n"
"    vcmpltps k2, zmm0, zmm12\n"
"    vminps zmm12, zmm0, zmm12\n"
"    vpblendmd zmm11{k2}, zmm11, zmm1\n"
"    vshufi64x2 zmm0, zmm12, zmm12, 0xb1\n"
"    vshufi64x2 zmm1, zmm11, zmm11, 0xb1\n"
"    vcmpltps k2, zmm0, zmm12\n"
"    vminps zmm12, zmm0, zmm12\n"
"    vpblendmd zmm11{k2}, zmm11, zmm1\n"
"    vpshufd zmm0, zmm12, 0x4e\n"
"    vpshufd zmm1, zmm11, 0x4e\n"
"    vcmpltps k2, zmm0, zmm12\n"
"    vminps zmm12, zmm0, zmm12\n"
"    vpblendmd zmm11{k2}, zmm11, zmm1\n"
"    vpshufd zmm0, zmm12, 0xb1\n"
"    vpshufd zmm1, zmm11, 0xb1\n"
"    vcmpltps k2, zmm0, zmm12\n"
"    vminps zmm12, zmm0, zmm12\n"
"    vpblendmd zmm11{k2}, zmm11, zmm1\n"
"    vpbroadcastd zmm12, xmm12\n"
"    vmovd dword ptr [rbx + 60], xmm11\n"
"    jmp .Lgc_stop\n"
".att_syntax prefix\n"
".size goose_crowd_advance_avx512, .-goose_crowd_advance_avx512\n"
);

#endif

static inline float goose_f32_from_u32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t goose_f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline void goose_meet_ball(
    const BvhNode_g *nodes,
    int64_t nodes_len,
    Walker_g *walker,
    int want_any
) {
    uint32_t *w = walker->w_g.e;
    uint32_t link = w[13];
    int64_t place = (int64_t)w[17];
    int64_t ni = place >> 4;
    int64_t lane = place & 15;
    if ((link & 7u) != 6u || ni >= nodes_len) return;
    const BvhNode_g *nd = &nodes[ni];
    float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
    float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
    float cx = (lx + hx) * 0.5f;
    float cy = (ly + hy) * 0.5f;
    float cz = (lz + hz) * 0.5f;
    float reach = (hx - lx) * 0.5f + (3e-5f / 6.0f);
    float fx = goose_f32_from_u32(w[6]), fy = goose_f32_from_u32(w[7]), fz = goose_f32_from_u32(w[8]);
    float dx = goose_f32_from_u32(w[9]), dy = goose_f32_from_u32(w[10]), dz = goose_f32_from_u32(w[11]);
    float end_t = goose_f32_from_u32(w[12]);
    float ax = cx - fx, ay = cy - fy, az = cz - fz;
    float mid = ax * dx + ay * dy + az * dz;
    float qx = ax - dx * mid, qy = ay - dy * mid, qz = az - dz * mid;
    float sq = reach * reach - qx * qx - qy * qy - qz * qz;
    const float graze = goose_f32_from_u32(0x2f946f1fu);
    if (sq > graze) {
        float half = sqrtf(sq);
        float en = fmaxf(mid - half, 0.0f);
        if (en < fminf(mid + half, end_t)) {
            w[12] = goose_f32_to_u32(en);
            w[15] = link - 1u;
            if (want_any) w[14] = 0u;
        }
    }
    w[13] = 7u;
}

static inline void goose_crowd_advance_fallback(
    const uint8_t *order,
    int64_t turns,
    Walker_g *walkers,
    uint8_t (*queues)[256],
    const BvhNode_g *nodes,
    int64_t nodes_len,
    const BallGeom_g *balls,
    int64_t balls_len,
    uint32_t enough
) {
    const float graze = goose_f32_from_u32(0x2f946f1fu);
    for (int64_t t = 0; t < turns; t++) {
        uint8_t num = order[t];
        uint32_t *w = walkers[num].w_g.e;
        uint32_t link = w[13];
        uint32_t depth = w[14];
        if (depth >= 16u) continue;
        uint32_t kind = link & 7u;
        int do_pop = 0;
        uint32_t pop_depth = depth;
        if (kind == 0u) {
            int64_t ni = (int64_t)(link >> 3);
            if (ni >= nodes_len) continue;
            const BvhNode_g *nd = &nodes[ni];
            float ix = goose_f32_from_u32(w[0]), iy = goose_f32_from_u32(w[1]), iz = goose_f32_from_u32(w[2]);
            float sx = goose_f32_from_u32(w[3]), sy = goose_f32_from_u32(w[4]), sz = goose_f32_from_u32(w[5]);
            float endf = goose_f32_from_u32(w[12]);
            uint32_t any = 0;
            uint32_t dst = 48u + 16u * (depth + 1u);
            for (int l = 0; l < 16; l++) {
                float ax = nd->boxes_g.e[0].e[l] * ix - sx, bx = nd->boxes_g.e[3].e[l] * ix - sx;
                float ay = nd->boxes_g.e[1].e[l] * iy - sy, by = nd->boxes_g.e[4].e[l] * iy - sy;
                float az = nd->boxes_g.e[2].e[l] * iz - sz, bz = nd->boxes_g.e[5].e[l] * iz - sz;
                float en = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
                float ex = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), endf));
                if (en < ex) { w[dst + l] = goose_f32_to_u32(en); any = 1u; }
                else { w[dst + l] = 0xffffffffu; }
            }
            w[18u + depth + 1u] = link;
            pop_depth = depth + any;
            do_pop = 1;
        } else if (kind < 5u) {
            int64_t r0 = (int64_t)(link >> 3);
            if (r0 + (int64_t)kind > balls_len) continue;
            float fx = goose_f32_from_u32(w[6]), fy = goose_f32_from_u32(w[7]), fz = goose_f32_from_u32(w[8]);
            float dx = goose_f32_from_u32(w[9]), dy = goose_f32_from_u32(w[10]), dz = goose_f32_from_u32(w[11]);
            float best_t = goose_f32_from_u32(w[12]);
            uint32_t best_c = w[15];
            for (uint32_t ri = 0; ri < kind; ri++) {
                const BallGeom_g *bg = &balls[r0 + ri];
                for (int l = 0; l < 16; l++) {
                    float ox = bg->cx_g.e[l] - fx, oy = bg->cy_g.e[l] - fy, oz = bg->cz_g.e[l] - fz;
                    float mid = ox * dx + oy * dy + oz * dz;
                    float px = dx * mid - ox, py = dy * mid - oy, pz = dz * mid - oz;
                    float sq = bg->reach_g.e[l] * bg->reach_g.e[l] - px * px - py * py - pz * pz;
                    if (sq > graze) {
                        float half = sqrtf(sq);
                        float en = fmaxf(mid - half, 0.0f);
                        float ex = fminf(mid + half, best_t);
                        if (en < ex) {
                            best_t = en;
                            best_c = (uint32_t)(((r0 + ri) << 5) | ((int64_t)l << 1));
                        }
                    }
                }
            }
            uint32_t end_bits = goose_f32_to_u32(best_t);
            w[15] = best_c;
            w[12] = end_bits;
            if (end_bits < enough) continue;
            do_pop = 1;
        } else if (kind == 5u) {
            uint32_t end_bits = w[16];
            w[15] = link;
            w[12] = end_bits;
            if (end_bits < enough) continue;
            do_pop = 1;
        } else if (kind == 7u && depth > 0u) {
            do_pop = 1;
        }
        if (do_pop) {
            uint32_t start = 48u + 16u * pop_depth;
            float endf = goose_f32_from_u32(w[12]);
            uint32_t best_k = 0xffffffffu;
            uint32_t best_l = 0;
            uint32_t live = 0;
            for (uint32_t l = 0; l < 16u; l++) {
                uint32_t k = w[start + l];
                if (k != 0xffffffffu && goose_f32_from_u32(k) < endf) live++;
                if (k < best_k) { best_k = k; best_l = l; }
            }
            uint32_t nlink = w[18u + pop_depth];
            int64_t ni = (int64_t)(nlink >> 3);
            if (ni >= nodes_len) continue;
            w[16] = best_k;
            w[start + best_l] = 0xffffffffu;
            w[17] = (nlink << 1) + best_l;
            uint32_t next_link = live == 0u ? 7u : nodes[ni].links_g.e[best_l];
            uint32_t new_depth = (live < 2u && pop_depth > 0u) ? (pop_depth - 1u) : pop_depth;
            w[14] = new_depth;
            w[13] = next_link;
            uint8_t *q = queues[next_link & 7u];
            uint8_t cnt = q[255];
            q[cnt] = num;
            q[255] = (uint8_t)(cnt + 1u);
        }
    }
}

// Fused crowd enter + walk + 2-pass branchless leave with BallNums and Surface prefetch.
static inline void goose_crowd_cast(
    sl_BvhNode_g nodes,
    sl_BallGeom_g balls,
    sl_BallNums_g ball_nums,
    sl_Surface_g surfaces,
    gs_u32 root_link,
    sl_Rays16_g rays,
    gs_u32 packets,
    uint8_t want_any,
    sl_Walker_g walkers,
    CrowdTurns_g *turns,
    gs_u32 *stuck_out
) {
    uint32_t pkts = packets & 0xffffu;
    if (pkts == 0u || root_link == 7u || rays.len < 16 || walkers.len < 256) {
        *stuck_out = 0u;
        return;
    }

    uint8_t *order = turns->order_g.e;
    uint8_t (*queues)[256] = (uint8_t (*)[256])turns->queues_g.e;
    uint8_t *fresh = turns->fresh_g.e;
    uint16_t active_masks[16];
    int64_t waiting = 0;

    // 1. Enter: fast mask extraction + compact walker init (frame 0 KEYS pre-init DEAD).
    uint32_t p = pkts;
    while (p != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(p);
        p &= p - 1u;
        const Rays16_g *rk = &rays.data[k];
        uint32_t mask = 0u;
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
        __m512 tv = _mm512_loadu_ps(rk->t_g.e);
        mask = (uint32_t)_mm512_cmp_ps_mask(tv, _mm512_set1_ps(16.0f), _CMP_GE_OQ);
#else
        for (int l = 0; l < 16; l++) {
            if (!(rk->t_g.e[l] < 16.0f)) mask |= (1u << l);
        }
#endif
        active_masks[k] = (uint16_t)mask;
        uint32_t m = mask;
        while (m != 0u) {
            uint32_t l = (uint32_t)__builtin_ctz(m);
            m &= m - 1u;
            uint32_t wi = (k << 4) | l;
            uint32_t *w = walkers.data[wi].w_g.e;
            w[0] = goose_f32_to_u32(rk->inverse_g.x_g.e[l]);
            w[1] = goose_f32_to_u32(rk->inverse_g.y_g.e[l]);
            w[2] = goose_f32_to_u32(rk->inverse_g.z_g.e[l]);
            w[3] = goose_f32_to_u32(-rk->neg_scaled_g.x_g.e[l]);
            w[4] = goose_f32_to_u32(-rk->neg_scaled_g.y_g.e[l]);
            w[5] = goose_f32_to_u32(-rk->neg_scaled_g.z_g.e[l]);
            w[6] = goose_f32_to_u32(rk->from_g.x_g.e[l]);
            w[7] = goose_f32_to_u32(rk->from_g.y_g.e[l]);
            w[8] = goose_f32_to_u32(rk->from_g.z_g.e[l]);
            w[9] = goose_f32_to_u32(rk->toward_g.x_g.e[l]);
            w[10] = goose_f32_to_u32(rk->toward_g.y_g.e[l]);
            w[11] = goose_f32_to_u32(rk->toward_g.z_g.e[l]);
            w[12] = 0x41800000u;
            w[13] = root_link;
            w[14] = 0u;
            w[15] = 1u;
            w[18] = 0u;
            fresh[waiting++] = (uint8_t)wi;
        }
    }

    if (waiting == 0) {
        *stuck_out = 0u;
        return;
    }

    // 2. Walk: interleaved software-prefetched BVH traversal.
    for (int q = 0; q < 8; q++) queues[q][255] = 0;
    const uint32_t enough = want_any ? 0x41800000u : 0u;
    for (int round = 0; round < 100000; round++) {
        uint8_t nb = queues[6][255];
        for (uint8_t i = 0; i < nb; i++) {
            goose_meet_ball(nodes.data, nodes.len, &walkers.data[queues[6][i]], (int)want_any);
        }
        int64_t count = 0;
        for (int qi = 7; qi >= 0; qi--) {
            uint8_t *q = queues[qi];
            uint8_t ql = q[255];
            if (ql > 0) {
                memcpy(order + count, q, 64);
                if (ql > 64) memcpy(order + count + 64, q + 64, 192);
                count += (int64_t)ql;
                if (count > 256) count = 256;
                q[255] = 0;
            }
        }
        int64_t room_left = count < 240 ? (240 - count) : 0;
        int64_t joining = waiting < room_left ? waiting : room_left;
        if (joining > 0) {
            waiting -= joining;
            memcpy(order + count, fresh + waiting, (size_t)joining);
            count += joining;
        }
        if (count == 0) break;

#if defined(__x86_64__) && !defined(__TINYC__)
#if defined(__AVX512F__)
        goose_crowd_advance_avx512(
            order, (uint64_t)count, walkers.data, queues,
            nodes.data, (uint64_t)nodes.len,
            balls.data, (uint64_t)balls.len, (uint64_t)enough
        );
#else
        if (__builtin_cpu_supports("avx512f")) {
            goose_crowd_advance_avx512(
                order, (uint64_t)count, walkers.data, queues,
                nodes.data, (uint64_t)nodes.len,
                balls.data, (uint64_t)balls.len, (uint64_t)enough
            );
        } else {
            goose_crowd_advance_fallback(
                order, count, walkers.data, queues,
                nodes.data, nodes.len, balls.data, balls.len, enough
            );
        }
#endif
#else
        goose_crowd_advance_fallback(
            order, count, walkers.data, queues,
            nodes.data, nodes.len, balls.data, balls.len, enough
        );
#endif
    }

    // 3. Leave: 2-pass prefetch for BallNums + Surfaces, branchless ID decode.
    uint32_t stuck = 0u;
    if (want_any) {
        p = pkts;
        while (p != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(p);
            p &= p - 1u;
            uint32_t m = active_masks[k];
            if (m == 0u) continue;
            Rays16_g *rk = &rays.data[k];
            float t_tmp[16];
            memcpy(t_tmp, rk->t_g.e, sizeof(t_tmp));
            int all_done = 1;
            while (m != 0u) {
                uint32_t l = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const uint32_t *w = walkers.data[(k << 4) | l].w_g.e;
                int done = ((w[13] & 7u) == 7u) & (w[14] == 0u);
                float et = goose_f32_from_u32(w[12]);
                int dark = et < 16.0f;
                t_tmp[l] = dark ? 0.0f : 16.0f;
                all_done &= (done | dark);
            }
            if (all_done) {
                memcpy(rk->t_g.e, t_tmp, sizeof(t_tmp));
            } else {
                stuck |= (1u << k);
            }
        }
    } else {
        const int64_t bn_len = ball_nums.len;
        const uint64_t surf_len = (uint64_t)(surfaces.len > 0 ? surfaces.len : 1);
        // Pass 3a: issue prefetches for all BallNums rows needed by ball hits.
        p = pkts;
        while (p != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(p);
            p &= p - 1u;
            uint32_t m = active_masks[k];
            while (m != 0u) {
                uint32_t l = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const uint32_t *w = walkers.data[(k << 4) | l].w_g.e;
                uint32_t cause = w[15];
                int64_t ri = (cause & 1u) ? 0 : (int64_t)(cause >> 5);
                if (ri < bn_len) {
                    __builtin_prefetch(&ball_nums.data[ri], 0, 1);
                }
            }
        }
        // Pass 3b: decode hits branchlessly + prefetch world.surfaces[thing] for shading!
        p = pkts;
        while (p != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(p);
            p &= p - 1u;
            uint32_t m = active_masks[k];
            if (m == 0u) continue;
            Rays16_g *rk = &rays.data[k];
            float t_tmp[16];
            uint32_t th_tmp[16];
            memcpy(t_tmp, rk->t_g.e, sizeof(t_tmp));
            memcpy(th_tmp, rk->thing_g.e, sizeof(th_tmp));
            int all_done = 1;
            while (m != 0u) {
                uint32_t l = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const uint32_t *w = walkers.data[(k << 4) | l].w_g.e;
                int done = ((w[13] & 7u) == 7u) & (w[14] == 0u);
                float et = goose_f32_from_u32(w[12]);
                uint32_t cause = w[15];
                uint32_t is_odd = cause & 1u;
                int64_t ri = is_odd ? 0 : (int64_t)(cause >> 5);
                uint32_t bnum = (ri < bn_len) ? ball_nums.data[ri].nums_g.e[(cause >> 1) & 15u] : 0u;
                uint32_t num = is_odd ? (cause >> 3) : bnum;
                uint32_t tid = ((uint64_t)num < surf_len) ? num : 0u;
                t_tmp[l] = et;
                th_tmp[l] = tid;
                all_done &= done;
                if (et > 0.0f && et < 16.0f) {
                    __builtin_prefetch(&surfaces.data[tid], 0, 1);
                }
            }
            if (all_done) {
                memcpy(rk->t_g.e, t_tmp, sizeof(t_tmp));
                memcpy(rk->thing_g.e, th_tmp, sizeof(th_tmp));
            } else {
                stuck |= (1u << k);
            }
        }
    }
    *stuck_out = stuck;
}

// 16-wide AVX-512 surface strike: zero stack store-forwarding stalls, true FMA.
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
static inline __m512 gs_rsqrt_nr(__m512 x) {
    __m512 r = _mm512_rsqrt14_ps(x);
    return _mm512_mul_ps(
        _mm512_mul_ps(_mm512_set1_ps(0.5f), r),
        _mm512_fnmadd_ps(_mm512_mul_ps(x, r), r, _mm512_set1_ps(3.0f))
    );
}

static inline __m512 gs_rcp_nr(__m512 x) {
    __m512 r = _mm512_rcp14_ps(x);
    return _mm512_mul_ps(r, _mm512_fnmadd_ps(x, r, _mm512_set1_ps(2.0f)));
}
#endif

static inline void goose_sun_init16(
    Rays16_g *sk, Turns16_g *d_th, Turns16_g *a_th,
    vec3_g_f32 sun_center, gs_f32 sun_radius,
    gs_f32 sun_sh2, gs_f32 sun_sc3, gs_f32 sun_ss3, SunHull_g *hull
);

static inline void goose_paths_strike16_core(
    Paths16_g *p,
    Rays16_g *r,
    Rays16_g *sun,
    sl_Surface_g surfaces,
    Turns16_g *die_th,
    gs_f32 sh_g,
    vec3_g_f32 sky,
    int is_last_bounce,
    Turns16_g *sun_d_th,
    Turns16_g *sun_a_th,
    vec3_g_f32 sun_center,
    gs_f32 sun_radius,
    gs_f32 sun_sh2,
    gs_f32 sun_sc3,
    gs_f32 sun_ss3,
    uint32_t *suns_ready_io,
    uint32_t kbit,
    SunHull_g *sun_hull_io,
    uint8_t *landed_out,
    uint8_t *sunny_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 far_v = _mm512_set1_ps(16.0f);
    const __m512 halfway = _mm512_set1_ps(1.5e-5f);
    const __m512 tv = _mm512_loadu_ps(r->t_g.e);
    const __mmask16 live_k = _mm512_cmp_ps_mask(tv, zero, _CMP_GT_OQ);
    const __mmask16 hit_k = live_k & _mm512_cmp_ps_mask(tv, far_v, _CMP_LT_OQ);
    const __mmask16 esc_k = live_k & (~hit_k);
    __m512 wx = _mm512_loadu_ps(p->weight_g.x_g.e);
    __m512 wy = _mm512_loadu_ps(p->weight_g.y_g.e);
    __m512 wz = _mm512_loadu_ps(p->weight_g.z_g.e);
    if (esc_k) {
        __m512 lx = _mm512_loadu_ps(p->light_g.x_g.e);
        __m512 ly = _mm512_loadu_ps(p->light_g.y_g.e);
        __m512 lz = _mm512_loadu_ps(p->light_g.z_g.e);
        _mm512_storeu_ps(p->light_g.x_g.e, _mm512_mask3_fmadd_ps(wx, _mm512_set1_ps(sky.x_g), lx, esc_k));
        _mm512_storeu_ps(p->light_g.y_g.e, _mm512_mask3_fmadd_ps(wy, _mm512_set1_ps(sky.y_g), ly, esc_k));
        _mm512_storeu_ps(p->light_g.z_g.e, _mm512_mask3_fmadd_ps(wz, _mm512_set1_ps(sky.z_g), lz, esc_k));
    }
    if (hit_k == 0) {
        *landed_out = 0;
        *sunny_out = 0;
        return;
    }
    if ((*suns_ready_io & kbit) == 0u) {
        goose_sun_init16(
            sun, sun_d_th, sun_a_th,
            sun_center, sun_radius, sun_sh2, sun_sc3, sun_ss3, sun_hull_io
        );
        *suns_ready_io |= kbit;
    }

    const uint32_t first_lane = (uint32_t)__builtin_ctz((uint32_t)hit_k);
    const uint32_t first_tid = r->thing_g.e[first_lane];
    const __m512i tids_v = _mm512_loadu_si512(r->thing_g.e);
    const __mmask16 same_k = _mm512_mask_cmpeq_epi32_mask(hit_k, tids_v, _mm512_set1_epi32((int)first_tid));

    __m512 s0, s1, s2, s3, s4, s5, s6, s7;
    __m512 p0, p1, p2, p3, p4, p5;
    int any_ball = 0, any_block = 0, has_glow = 1;

    if (same_k == hit_k) {
        const Surface_g *sf = &surfaces.data[(int64_t)first_tid < surfaces.len ? first_tid : 0u];
        s0 = _mm512_set1_ps(sf->shape_g.e[0]);
        s1 = _mm512_set1_ps(sf->shape_g.e[1]);
        s2 = _mm512_set1_ps(sf->shape_g.e[2]);
        s3 = _mm512_set1_ps(sf->shape_g.e[3]);
        s4 = _mm512_set1_ps(sf->shape_g.e[4]);
        s5 = _mm512_set1_ps(sf->shape_g.e[5]);
        s6 = _mm512_set1_ps(sf->shape_g.e[6]);
        s7 = _mm512_set1_ps(sf->shape_g.e[7]);
        p0 = _mm512_set1_ps(sf->paint_g.e[0]);
        p1 = _mm512_set1_ps(sf->paint_g.e[1]);
        p2 = _mm512_set1_ps(sf->paint_g.e[2]);
        p3 = _mm512_set1_ps(sf->paint_g.e[3]);
        p4 = _mm512_set1_ps(sf->paint_g.e[4]);
        p5 = _mm512_set1_ps(sf->paint_g.e[5]);
        any_ball = sf->shape_g.e[6] > 0.0f;
        any_block = !any_ball;
        has_glow = (sf->paint_g.e[3] != 0.0f) | (sf->paint_g.e[4] != 0.0f) | (sf->paint_g.e[5] != 0.0f);
    } else {
        // Load 16 full 64-byte Surfaces into 16 ZMM registers and transpose in-register!
        const Surface_g *base = surfaces.data;
        const int64_t slen = surfaces.len;
        const uint32_t safe_first = (int64_t)first_tid < slen ? first_tid : 0u;
        __m512 u[4][4];
        for (int g = 0; g < 4; g++) {
            __m512 rows[4];
            for (int j = 0; j < 4; j++) {
                int l = g * 4 + j;
                uint32_t tid = ((hit_k >> l) & 1u) ? r->thing_g.e[l] : safe_first;
                if ((int64_t)tid >= slen) tid = safe_first;
                rows[j] = _mm512_loadu_ps(base[tid].shape_g.e);
            }
            __m512 t0 = _mm512_unpacklo_ps(rows[0], rows[1]);
            __m512 t1 = _mm512_unpackhi_ps(rows[0], rows[1]);
            __m512 t2 = _mm512_unpacklo_ps(rows[2], rows[3]);
            __m512 t3 = _mm512_unpackhi_ps(rows[2], rows[3]);
            u[g][0] = _mm512_shuffle_ps(t0, t2, 0x44);
            u[g][1] = _mm512_shuffle_ps(t0, t2, 0xEE);
            u[g][2] = _mm512_shuffle_ps(t1, t3, 0x44);
            u[g][3] = _mm512_shuffle_ps(t1, t3, 0xEE);
        }
        __m512 cols[14];
        for (int m = 0; m < 4; m++) {
            __m512 q0 = _mm512_shuffle_f32x4(u[0][m], u[1][m], 0x44);
            __m512 q1 = _mm512_shuffle_f32x4(u[2][m], u[3][m], 0x44);
            __m512 q2 = _mm512_shuffle_f32x4(u[0][m], u[1][m], 0xEE);
            __m512 q3 = _mm512_shuffle_f32x4(u[2][m], u[3][m], 0xEE);
            cols[0 + m] = _mm512_shuffle_f32x4(q0, q1, 0x88);
            cols[4 + m] = _mm512_shuffle_f32x4(q0, q1, 0xDD);
            cols[8 + m] = _mm512_shuffle_f32x4(q2, q3, 0x88);
            if (m < 2) cols[12 + m] = _mm512_shuffle_f32x4(q2, q3, 0xDD);
        }
        s0 = cols[0]; s1 = cols[1]; s2 = cols[2]; s3 = cols[3];
        s4 = cols[4]; s5 = cols[5]; s6 = cols[6]; s7 = cols[7];
        p0 = cols[8]; p1 = cols[9]; p2 = cols[10];
        p3 = cols[11]; p4 = cols[12]; p5 = cols[13];
        __mmask16 ball_k = _mm512_mask_cmp_ps_mask(hit_k, s6, zero, _CMP_GT_OQ);
        any_ball = (ball_k != 0);
        any_block = (ball_k != hit_k);
    }

    const __m512 rfx = _mm512_loadu_ps(r->from_g.x_g.e);
    const __m512 rfy = _mm512_loadu_ps(r->from_g.y_g.e);
    const __m512 rfz = _mm512_loadu_ps(r->from_g.z_g.e);
    const __m512 rdx = _mm512_loadu_ps(r->toward_g.x_g.e);
    const __m512 rdy = _mm512_loadu_ps(r->toward_g.y_g.e);
    const __m512 rdz = _mm512_loadu_ps(r->toward_g.z_g.e);

    __m512 nx, ny, nz, px, py, pz;
    if (!any_ball) {
        __m512 sx = _mm512_fmadd_ps(rdx, tv, rfx);
        __m512 sy = _mm512_fmadd_ps(rdy, tv, rfy);
        __m512 sz = _mm512_fmadd_ps(rdz, tv, rfz);
        __mmask16 rx = _mm512_cmp_ps_mask(rdx, zero, _CMP_GT_OQ);
        __mmask16 ry = _mm512_cmp_ps_mask(rdy, zero, _CMP_GT_OQ);
        __mmask16 rz = _mm512_cmp_ps_mask(rdz, zero, _CMP_GT_OQ);
        __m512 htx = _mm512_mask_sub_ps(_mm512_sub_ps(sx, s3), rx, s0, sx);
        __m512 hty = _mm512_mask_sub_ps(_mm512_sub_ps(sy, s4), ry, s1, sy);
        __m512 htz = _mm512_mask_sub_ps(_mm512_sub_ps(sz, s5), rz, s2, sz);
        __mmask16 on_x = _mm512_cmp_ps_mask(_mm512_max_ps(hty, htz), htx, _CMP_LT_OQ);
        __mmask16 on_y = (~on_x) & _mm512_cmp_ps_mask(htz, hty, _CMP_LT_OQ);
        __mmask16 on_z = (~on_x) & (~on_y);
        __m512 neg_one = _mm512_set1_ps(-1.0f);
        nx = _mm512_maskz_mov_ps(on_x, _mm512_mask_blend_ps(rx, one, neg_one));
        ny = _mm512_maskz_mov_ps(on_y, _mm512_mask_blend_ps(ry, one, neg_one));
        nz = _mm512_maskz_mov_ps(on_z, _mm512_mask_blend_ps(rz, one, neg_one));
        __m512 push = _mm512_sub_ps(halfway, _mm512_max_ps(htx, _mm512_max_ps(hty, htz)));
        px = _mm512_fmadd_ps(nx, push, sx);
        py = _mm512_fmadd_ps(ny, push, sy);
        pz = _mm512_fmadd_ps(nz, push, sz);
    } else if (!any_block) {
        __m512 cx = _mm512_mul_ps(_mm512_add_ps(s0, s3), half);
        __m512 cy = _mm512_mul_ps(_mm512_add_ps(s1, s4), half);
        __m512 cz = _mm512_mul_ps(_mm512_add_ps(s2, s5), half);
        __m512 rad_out = _mm512_fmadd_ps(_mm512_sub_ps(s3, s0), half, halfway);
        __m512 ox = _mm512_fmadd_ps(rdx, tv, _mm512_sub_ps(rfx, cx));
        __m512 oy = _mm512_fmadd_ps(rdy, tv, _mm512_sub_ps(rfy, cy));
        __m512 oz = _mm512_fmadd_ps(rdz, tv, _mm512_sub_ps(rfz, cz));
        __m512 d2 = _mm512_fmadd_ps(oz, oz, _mm512_fmadd_ps(oy, oy, _mm512_mul_ps(ox, ox)));
        __mmask16 pos_k = _mm512_cmp_ps_mask(d2, zero, _CMP_GT_OQ);
        __m512 inv = gs_rsqrt_nr(_mm512_mask_blend_ps(pos_k, one, d2));
        nx = _mm512_mul_ps(ox, inv);
        ny = _mm512_mul_ps(oy, inv);
        nz = _mm512_mul_ps(oz, inv);
        px = _mm512_fmadd_ps(nx, rad_out, cx);
        py = _mm512_fmadd_ps(ny, rad_out, cy);
        pz = _mm512_fmadd_ps(nz, rad_out, cz);
    } else {
        __m512 sx = _mm512_fmadd_ps(rdx, tv, rfx);
        __m512 sy = _mm512_fmadd_ps(rdy, tv, rfy);
        __m512 sz = _mm512_fmadd_ps(rdz, tv, rfz);
        __mmask16 rx = _mm512_cmp_ps_mask(rdx, zero, _CMP_GT_OQ);
        __mmask16 ry = _mm512_cmp_ps_mask(rdy, zero, _CMP_GT_OQ);
        __mmask16 rz = _mm512_cmp_ps_mask(rdz, zero, _CMP_GT_OQ);
        __m512 htx = _mm512_mask_sub_ps(_mm512_sub_ps(sx, s3), rx, s0, sx);
        __m512 hty = _mm512_mask_sub_ps(_mm512_sub_ps(sy, s4), ry, s1, sy);
        __m512 htz = _mm512_mask_sub_ps(_mm512_sub_ps(sz, s5), rz, s2, sz);
        __mmask16 on_x = _mm512_cmp_ps_mask(_mm512_max_ps(hty, htz), htx, _CMP_LT_OQ);
        __mmask16 on_y = (~on_x) & _mm512_cmp_ps_mask(htz, hty, _CMP_LT_OQ);
        __mmask16 on_z = (~on_x) & (~on_y);
        __m512 neg_one = _mm512_set1_ps(-1.0f);
        __m512 bnx = _mm512_maskz_mov_ps(on_x, _mm512_mask_blend_ps(rx, one, neg_one));
        __m512 bny = _mm512_maskz_mov_ps(on_y, _mm512_mask_blend_ps(ry, one, neg_one));
        __m512 bnz = _mm512_maskz_mov_ps(on_z, _mm512_mask_blend_ps(rz, one, neg_one));
        __m512 push = _mm512_sub_ps(halfway, _mm512_max_ps(htx, _mm512_max_ps(hty, htz)));
        __m512 bpx = _mm512_fmadd_ps(bnx, push, sx);
        __m512 bpy = _mm512_fmadd_ps(bny, push, sy);
        __m512 bpz = _mm512_fmadd_ps(bnz, push, sz);

        __m512 cx = _mm512_mul_ps(_mm512_add_ps(s0, s3), half);
        __m512 cy = _mm512_mul_ps(_mm512_add_ps(s1, s4), half);
        __m512 cz = _mm512_mul_ps(_mm512_add_ps(s2, s5), half);
        __m512 rad_out = _mm512_fmadd_ps(_mm512_sub_ps(s3, s0), half, halfway);
        __m512 ox = _mm512_fmadd_ps(rdx, tv, _mm512_sub_ps(rfx, cx));
        __m512 oy = _mm512_fmadd_ps(rdy, tv, _mm512_sub_ps(rfy, cy));
        __m512 oz = _mm512_fmadd_ps(rdz, tv, _mm512_sub_ps(rfz, cz));
        __m512 d2 = _mm512_fmadd_ps(oz, oz, _mm512_fmadd_ps(oy, oy, _mm512_mul_ps(ox, ox)));
        __mmask16 pos_k = _mm512_cmp_ps_mask(d2, zero, _CMP_GT_OQ);
        __m512 inv = gs_rsqrt_nr(_mm512_mask_blend_ps(pos_k, one, d2));
        __m512 snx = _mm512_mul_ps(ox, inv);
        __m512 sny = _mm512_mul_ps(oy, inv);
        __m512 snz = _mm512_mul_ps(oz, inv);
        __m512 spx = _mm512_fmadd_ps(snx, rad_out, cx);
        __m512 spy = _mm512_fmadd_ps(sny, rad_out, cy);
        __m512 spz = _mm512_fmadd_ps(snz, rad_out, cz);

        __mmask16 ball_k = _mm512_cmp_ps_mask(s6, zero, _CMP_GT_OQ);
        nx = _mm512_mask_blend_ps(ball_k, bnx, snx);
        ny = _mm512_mask_blend_ps(ball_k, bny, sny);
        nz = _mm512_mask_blend_ps(ball_k, bnz, snz);
        px = _mm512_mask_blend_ps(ball_k, bpx, spx);
        py = _mm512_mask_blend_ps(ball_k, bpy, spy);
        pz = _mm512_mask_blend_ps(ball_k, bpz, spz);
    }

    __mmask16 matte_k;
    if (same_k == hit_k && surfaces.data[(int64_t)first_tid < surfaces.len ? first_tid : 0u].shape_g.e[7] == 0.0f) {
        matte_k = hit_k;
    } else {
        __m512 ds = _mm512_add_ps(_mm512_loadu_ps(die_th->part_g.e), _mm512_set1_ps(sh_g));
        __mmask16 wrap_k = _mm512_cmp_ps_mask(ds, one, _CMP_GT_OQ);
        __m512 dv = _mm512_mask_sub_ps(ds, wrap_k, ds, one);
        matte_k = hit_k & _mm512_cmp_ps_mask(s7, dv, _CMP_LT_OQ);
    }

    __mmask16 sun_k = 0;
    if (matte_k) {
        __m512 stx = _mm512_loadu_ps(sun->toward_g.x_g.e);
        __m512 sty = _mm512_loadu_ps(sun->toward_g.y_g.e);
        __m512 stz = _mm512_loadu_ps(sun->toward_g.z_g.e);
        __m512 cos_s = _mm512_fmadd_ps(stz, nz, _mm512_fmadd_ps(sty, ny, _mm512_mul_ps(stx, nx)));
        sun_k = matte_k & _mm512_cmp_ps_mask(cos_s, zero, _CMP_GT_OQ);
    }

    if (has_glow) {
        __m512 lx = _mm512_loadu_ps(p->light_g.x_g.e);
        __m512 ly = _mm512_loadu_ps(p->light_g.y_g.e);
        __m512 lz = _mm512_loadu_ps(p->light_g.z_g.e);
        _mm512_storeu_ps(p->light_g.x_g.e, _mm512_mask3_fmadd_ps(wx, p3, lx, hit_k));
        _mm512_storeu_ps(p->light_g.y_g.e, _mm512_mask3_fmadd_ps(wy, p4, ly, hit_k));
        _mm512_storeu_ps(p->light_g.z_g.e, _mm512_mask3_fmadd_ps(wz, p5, lz, hit_k));
    }

    if (!is_last_bounce || sun_k) {
        _mm512_storeu_ps(p->normal_g.x_g.e, nx);
        _mm512_storeu_ps(p->normal_g.y_g.e, ny);
        _mm512_storeu_ps(p->normal_g.z_g.e, nz);
        _mm512_storeu_ps(p->weight_g.x_g.e, _mm512_mul_ps(wx, p0));
        _mm512_storeu_ps(p->weight_g.y_g.e, _mm512_mul_ps(wy, p1));
        _mm512_storeu_ps(p->weight_g.z_g.e, _mm512_mul_ps(wz, p2));
    }

    if (!is_last_bounce) {
        _mm512_storeu_ps(r->from_g.x_g.e, px);
        _mm512_storeu_ps(r->from_g.y_g.e, py);
        _mm512_storeu_ps(r->from_g.z_g.e, pz);
        _mm512_storeu_ps(r->t_g.e, _mm512_mask_blend_ps(hit_k, zero, far_v));
        p->matte_g = (uint32_t)matte_k;
    }

    if (sun_k) {
        _mm512_storeu_ps(sun->from_g.x_g.e, px);
        _mm512_storeu_ps(sun->from_g.y_g.e, py);
        _mm512_storeu_ps(sun->from_g.z_g.e, pz);
        __m512 six = _mm512_loadu_ps(sun->inverse_g.x_g.e);
        __m512 siy = _mm512_loadu_ps(sun->inverse_g.y_g.e);
        __m512 siz = _mm512_loadu_ps(sun->inverse_g.z_g.e);
        _mm512_storeu_ps(sun->neg_scaled_g.x_g.e, _mm512_fnmadd_ps(px, six, zero));
        _mm512_storeu_ps(sun->neg_scaled_g.y_g.e, _mm512_fnmadd_ps(py, siy, zero));
        _mm512_storeu_ps(sun->neg_scaled_g.z_g.e, _mm512_fnmadd_ps(pz, siz, zero));
        _mm512_storeu_ps(sun->t_g.e, _mm512_mask_blend_ps(sun_k, zero, far_v));
    } else if (!is_last_bounce) {
        _mm512_storeu_ps(sun->t_g.e, zero);
    }

    *landed_out = (!is_last_bounce || sun_k) ? 1 : 0;
    *sunny_out = (sun_k != 0) ? 1 : 0;
#else
    uint32_t hit_any = 0u;
    for (int l = 0; l < 16; l++) {
        float t = r->t_g.e[l];
        if (t > 0.0f) {
            if (t < 16.0f) hit_any = 1u;
            else {
                p->light_g.x_g.e[l] += p->weight_g.x_g.e[l] * sky.x_g;
                p->light_g.y_g.e[l] += p->weight_g.y_g.e[l] * sky.y_g;
                p->light_g.z_g.e[l] += p->weight_g.z_g.e[l] * sky.z_g;
                r->t_g.e[l] = 0.0f;
            }
        }
    }
    if (!hit_any) { *landed_out = 0; *sunny_out = 0; return; }
    if ((*suns_ready_io & kbit) == 0u) {
        goose_sun_init16(
            sun, sun_d_th, sun_a_th,
            sun_center, sun_radius, sun_sh2, sun_sc3, sun_ss3, sun_hull_io
        );
        *suns_ready_io |= kbit;
    }
    uint32_t matte_mask = 0u, sunny_mask = 0u;
    for (int l = 0; l < 16; l++) {
        float t = r->t_g.e[l];
        int is_hit = (t > 0.0f && t < 16.0f);
        if (!is_hit) {
            r->t_g.e[l] = 0.0f;
            sun->t_g.e[l] = 0.0f;
            continue;
        }
        uint32_t tid = r->thing_g.e[l];
        const Surface_g *sf = &surfaces.data[(int64_t)tid < surfaces.len ? tid : 0u];
        const float *s = sf->shape_g.e;
        const float *pt = sf->paint_g.e;
        float nx, ny, nz, px, py, pz;
        if (s[6] <= 0.0f) {
            float sx = r->from_g.x_g.e[l] + r->toward_g.x_g.e[l] * t;
            float sy = r->from_g.y_g.e[l] + r->toward_g.y_g.e[l] * t;
            float sz = r->from_g.z_g.e[l] + r->toward_g.z_g.e[l] * t;
            int rx = r->toward_g.x_g.e[l] > 0.0f, ry = r->toward_g.y_g.e[l] > 0.0f, rz = r->toward_g.z_g.e[l] > 0.0f;
            float htx = rx ? (s[0] - sx) : (sx - s[3]);
            float hty = ry ? (s[1] - sy) : (sy - s[4]);
            float htz = rz ? (s[2] - sz) : (sz - s[5]);
            int on_x = fmaxf(hty, htz) < htx;
            int on_y = !on_x && (htz < hty);
            nx = on_x ? (rx ? -1.0f : 1.0f) : 0.0f;
            ny = on_y ? (ry ? -1.0f : 1.0f) : 0.0f;
            nz = (!on_x && !on_y) ? (rz ? -1.0f : 1.0f) : 0.0f;
            float push = 1.5e-5f - fmaxf(htx, fmaxf(hty, htz));
            px = sx + nx * push; py = sy + ny * push; pz = sz + nz * push;
        } else {
            float cx = (s[0] + s[3]) * 0.5f, cy = (s[1] + s[4]) * 0.5f, cz = (s[2] + s[5]) * 0.5f;
            float rad_out = (s[3] - s[0]) * 0.5f + 1.5e-5f;
            float ox = r->toward_g.x_g.e[l] * t + (r->from_g.x_g.e[l] - cx);
            float oy = r->toward_g.y_g.e[l] * t + (r->from_g.y_g.e[l] - cy);
            float oz = r->toward_g.z_g.e[l] * t + (r->from_g.z_g.e[l] - cz);
            float d2 = ox * ox + oy * oy + oz * oz;
            float inv = 1.0f / sqrtf(d2 > 0.0f ? d2 : 1.0f);
            nx = ox * inv; ny = oy * inv; nz = oz * inv;
            px = cx + nx * rad_out; py = cy + ny * rad_out; pz = cz + nz * rad_out;
        }
        float ds = die_th->part_g.e[l] + sh_g;
        float dv = ds > 1.0f ? ds - 1.0f : ds;
        int is_matte = s[7] < dv;
        float cos_s = sun->toward_g.x_g.e[l] * nx + sun->toward_g.y_g.e[l] * ny + sun->toward_g.z_g.e[l] * nz;
        int is_sun = is_matte && (cos_s > 0.0f);
        p->normal_g.x_g.e[l] = nx; p->normal_g.y_g.e[l] = ny; p->normal_g.z_g.e[l] = nz;
        p->light_g.x_g.e[l] += p->weight_g.x_g.e[l] * pt[3];
        p->light_g.y_g.e[l] += p->weight_g.y_g.e[l] * pt[4];
        p->light_g.z_g.e[l] += p->weight_g.z_g.e[l] * pt[5];
        p->weight_g.x_g.e[l] *= pt[0]; p->weight_g.y_g.e[l] *= pt[1]; p->weight_g.z_g.e[l] *= pt[2];
        r->from_g.x_g.e[l] = px; r->from_g.y_g.e[l] = py; r->from_g.z_g.e[l] = pz;
        r->t_g.e[l] = 16.0f;
        sun->from_g.x_g.e[l] = px; sun->from_g.y_g.e[l] = py; sun->from_g.z_g.e[l] = pz;
        sun->neg_scaled_g.x_g.e[l] = -(px * sun->inverse_g.x_g.e[l]);
        sun->neg_scaled_g.y_g.e[l] = -(py * sun->inverse_g.y_g.e[l]);
        sun->neg_scaled_g.z_g.e[l] = -(pz * sun->inverse_g.z_g.e[l]);
        sun->t_g.e[l] = is_sun ? 16.0f : 0.0f;
        if (is_matte) matte_mask |= (1u << l);
        if (is_sun) sunny_mask |= (1u << l);
    }
    p->matte_g = matte_mask;
    *landed_out = (!is_last_bounce || sunny_mask != 0u) ? 1 : 0;
    *sunny_out = sunny_mask != 0u ? 1 : 0;
#endif
}

// =========================================================================
// AVX-512 FMA packet intersection, beam culling, lone-ray, and scatter kernels
// (bypassing Goose's global -ffp-contract=off so fast.goose gets true FMAs
// and single-instruction AVX-512 mask extractions without touching plain.goose)
// =========================================================================

static inline void goose_box_meet_mask16(
    gs_f32 lx, gs_f32 ly, gs_f32 lz, gs_f32 hx, gs_f32 hy, gs_f32 hz,
    Rays16_g *r,
    gs_u32 *mask_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
    __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(lx), ix, kx);
    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(hx), ix, kx);
    __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
    __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(ly), iy, ky);
    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(hy), iy, ky);
    __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
    __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(lz), iz, kz);
    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(hz), iz, kz);
    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                              _mm512_max_ps(_mm512_min_ps(az, bz), _mm512_setzero_ps()));
    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                              _mm512_min_ps(_mm512_max_ps(az, bz), _mm512_loadu_ps(r->t_g.e)));
    *mask_out = (uint32_t)_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
#else
    uint32_t m = 0u;
    for (int l = 0; l < 16; l++) {
        float ax = lx * r->inverse_g.x_g.e[l] + r->neg_scaled_g.x_g.e[l];
        float bx = hx * r->inverse_g.x_g.e[l] + r->neg_scaled_g.x_g.e[l];
        float ay = ly * r->inverse_g.y_g.e[l] + r->neg_scaled_g.y_g.e[l];
        float by = hy * r->inverse_g.y_g.e[l] + r->neg_scaled_g.y_g.e[l];
        float az = lz * r->inverse_g.z_g.e[l] + r->neg_scaled_g.z_g.e[l];
        float bz = hz * r->inverse_g.z_g.e[l] + r->neg_scaled_g.z_g.e[l];
        float en = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
        float ex = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), r->t_g.e[l]));
        if (en < ex) m |= (1u << l);
    }
    *mask_out = m;
#endif
}

static inline void goose_box_strike_first16(
    gs_f32 lx, gs_f32 ly, gs_f32 lz, gs_f32 hx, gs_f32 hy, gs_f32 hz,
    Rays16_g *r,
    gs_u32 thing
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
    __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(lx), ix, kx);
    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(hx), ix, kx);
    __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
    __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(ly), iy, ky);
    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(hy), iy, ky);
    __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
    __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(lz), iz, kz);
    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(hz), iz, kz);
    __m512 tv = _mm512_loadu_ps(r->t_g.e);
    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                              _mm512_max_ps(_mm512_min_ps(az, bz), _mm512_setzero_ps()));
    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                              _mm512_min_ps(_mm512_max_ps(az, bz), tv));
    __mmask16 hk = _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
    if (hk) {
        _mm512_mask_storeu_ps(r->t_g.e, hk, en);
        _mm512_mask_storeu_epi32(r->thing_g.e, hk, _mm512_set1_epi32((int)thing));
    }
#else
    for (int l = 0; l < 16; l++) {
        float ax = lx * r->inverse_g.x_g.e[l] + r->neg_scaled_g.x_g.e[l];
        float bx = hx * r->inverse_g.x_g.e[l] + r->neg_scaled_g.x_g.e[l];
        float ay = ly * r->inverse_g.y_g.e[l] + r->neg_scaled_g.y_g.e[l];
        float by = hy * r->inverse_g.y_g.e[l] + r->neg_scaled_g.y_g.e[l];
        float az = lz * r->inverse_g.z_g.e[l] + r->neg_scaled_g.z_g.e[l];
        float bz = hz * r->inverse_g.z_g.e[l] + r->neg_scaled_g.z_g.e[l];
        float en = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
        float ex = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), r->t_g.e[l]));
        if (en < ex) { r->t_g.e[l] = en; r->thing_g.e[l] = thing; }
    }
#endif
}

static inline void goose_box_strike_any16(
    gs_f32 lx, gs_f32 ly, gs_f32 lz, gs_f32 hx, gs_f32 hy, gs_f32 hz,
    Rays16_g *r,
    uint8_t *alive_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 zero = _mm512_setzero_ps();
    __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
    __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(lx), ix, kx);
    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(hx), ix, kx);
    __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
    __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(ly), iy, ky);
    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(hy), iy, ky);
    __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
    __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(lz), iz, kz);
    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(hz), iz, kz);
    __m512 tv = _mm512_loadu_ps(r->t_g.e);
    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                              _mm512_min_ps(_mm512_max_ps(az, bz), tv));
    __mmask16 hk = _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
    __m512 nt = _mm512_mask_blend_ps(hk, tv, zero);
    if (hk) _mm512_storeu_ps(r->t_g.e, nt);
    *alive_out = (_mm512_cmp_ps_mask(nt, zero, _CMP_GT_OQ) != 0) ? 1 : 0;
#else
    uint8_t alive = 0;
    for (int l = 0; l < 16; l++) {
        float ax = lx * r->inverse_g.x_g.e[l] + r->neg_scaled_g.x_g.e[l];
        float bx = hx * r->inverse_g.x_g.e[l] + r->neg_scaled_g.x_g.e[l];
        float ay = ly * r->inverse_g.y_g.e[l] + r->neg_scaled_g.y_g.e[l];
        float by = hy * r->inverse_g.y_g.e[l] + r->neg_scaled_g.y_g.e[l];
        float az = lz * r->inverse_g.z_g.e[l] + r->neg_scaled_g.z_g.e[l];
        float bz = hz * r->inverse_g.z_g.e[l] + r->neg_scaled_g.z_g.e[l];
        float en = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
        float ex = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), r->t_g.e[l]));
        if (en < ex) r->t_g.e[l] = 0.0f;
        if (r->t_g.e[l] > 0.0f) alive = 1;
    }
    *alive_out = alive;
#endif
}

static inline void goose_ball_strike_first16(
    gs_f32 cx, gs_f32 cy, gs_f32 cz, gs_f32 reach,
    Rays16_g *r,
    gs_u32 thing
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 zero = _mm512_setzero_ps();
    __m512 ax = _mm512_sub_ps(_mm512_set1_ps(cx), _mm512_loadu_ps(r->from_g.x_g.e));
    __m512 ay = _mm512_sub_ps(_mm512_set1_ps(cy), _mm512_loadu_ps(r->from_g.y_g.e));
    __m512 az = _mm512_sub_ps(_mm512_set1_ps(cz), _mm512_loadu_ps(r->from_g.z_g.e));
    __m512 dx = _mm512_loadu_ps(r->toward_g.x_g.e);
    __m512 dy = _mm512_loadu_ps(r->toward_g.y_g.e);
    __m512 dz = _mm512_loadu_ps(r->toward_g.z_g.e);
    __m512 mid = _mm512_fmadd_ps(az, dz, _mm512_fmadd_ps(ay, dy, _mm512_mul_ps(ax, dx)));
    __m512 qx = _mm512_fnmadd_ps(dx, mid, ax);
    __m512 qy = _mm512_fnmadd_ps(dy, mid, ay);
    __m512 qz = _mm512_fnmadd_ps(dz, mid, az);
    __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_set1_ps(reach * reach))));
    __mmask16 dk = _mm512_cmp_ps_mask(_mm512_set1_ps(goose_f32_from_u32(0x2f946f1fu)), sq, _CMP_LT_OQ);
    if (dk) {
        __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
        __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
        __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), _mm512_loadu_ps(r->t_g.e));
        __mmask16 hk = dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
        if (hk) {
            _mm512_mask_storeu_ps(r->t_g.e, hk, en);
            _mm512_mask_storeu_epi32(r->thing_g.e, hk, _mm512_set1_epi32((int)thing));
        }
    }
#else
    float r2 = reach * reach, graze = goose_f32_from_u32(0x2f946f1fu);
    for (int l = 0; l < 16; l++) {
        float ax = cx - r->from_g.x_g.e[l], ay = cy - r->from_g.y_g.e[l], az = cz - r->from_g.z_g.e[l];
        float dx = r->toward_g.x_g.e[l], dy = r->toward_g.y_g.e[l], dz = r->toward_g.z_g.e[l];
        float mid = ax * dx + ay * dy + az * dz;
        float qx = ax - dx * mid, qy = ay - dy * mid, qz = az - dz * mid;
        float sq = r2 - (qx * qx + qy * qy + qz * qz);
        if (sq > graze) {
            float half = sqrtf(sq);
            float en = fmaxf(mid - half, 0.0f);
            if (en < fminf(mid + half, r->t_g.e[l])) { r->t_g.e[l] = en; r->thing_g.e[l] = thing; }
        }
    }
#endif
}

static inline void goose_ball_strike_any16(
    gs_f32 cx, gs_f32 cy, gs_f32 cz, gs_f32 reach,
    Rays16_g *r,
    uint8_t *alive_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 zero = _mm512_setzero_ps();
    __m512 tv = _mm512_loadu_ps(r->t_g.e);
    __m512 ax = _mm512_sub_ps(_mm512_set1_ps(cx), _mm512_loadu_ps(r->from_g.x_g.e));
    __m512 ay = _mm512_sub_ps(_mm512_set1_ps(cy), _mm512_loadu_ps(r->from_g.y_g.e));
    __m512 az = _mm512_sub_ps(_mm512_set1_ps(cz), _mm512_loadu_ps(r->from_g.z_g.e));
    __m512 dx = _mm512_loadu_ps(r->toward_g.x_g.e);
    __m512 dy = _mm512_loadu_ps(r->toward_g.y_g.e);
    __m512 dz = _mm512_loadu_ps(r->toward_g.z_g.e);
    __m512 mid = _mm512_fmadd_ps(az, dz, _mm512_fmadd_ps(ay, dy, _mm512_mul_ps(ax, dx)));
    __m512 qx = _mm512_fnmadd_ps(dx, mid, ax);
    __m512 qy = _mm512_fnmadd_ps(dy, mid, ay);
    __m512 qz = _mm512_fnmadd_ps(dz, mid, az);
    __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_set1_ps(reach * reach))));
    __mmask16 dk = _mm512_cmp_ps_mask(_mm512_set1_ps(goose_f32_from_u32(0x2f946f1fu)), sq, _CMP_LT_OQ);
    __m512 nt = tv;
    if (dk) {
        __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
        __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
        __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), tv);
        __mmask16 hk = dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
        if (hk) {
            nt = _mm512_mask_blend_ps(hk, tv, zero);
            _mm512_storeu_ps(r->t_g.e, nt);
        }
    }
    *alive_out = (_mm512_cmp_ps_mask(nt, zero, _CMP_GT_OQ) != 0) ? 1 : 0;
#else
    float r2 = reach * reach, graze = goose_f32_from_u32(0x2f946f1fu);
    uint8_t alive = 0;
    for (int l = 0; l < 16; l++) {
        float ax = cx - r->from_g.x_g.e[l], ay = cy - r->from_g.y_g.e[l], az = cz - r->from_g.z_g.e[l];
        float dx = r->toward_g.x_g.e[l], dy = r->toward_g.y_g.e[l], dz = r->toward_g.z_g.e[l];
        float mid = ax * dx + ay * dy + az * dz;
        float qx = ax - dx * mid, qy = ay - dy * mid, qz = az - dz * mid;
        float sq = r2 - (qx * qx + qy * qy + qz * qz);
        if (sq > graze) {
            float half = sqrtf(sq);
            if (fmaxf(mid - half, 0.0f) < fminf(mid + half, r->t_g.e[l])) r->t_g.e[l] = 0.0f;
        }
        if (r->t_g.e[l] > 0.0f) alive = 1;
    }
    *alive_out = alive;
#endif
}

static inline void goose_beam_meet_boxes16(
    BeamBox_g beam,
    a6_a16_f32 *bx,
    gs_u32 *mask_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 htx = _mm512_fmadd_ps(_mm512_loadu_ps(bx->e[0].e), _mm512_set1_ps(beam.high_g.inverse_g.x_g), _mm512_set1_ps(beam.high_g.neg_scaled_g.x_g));
    __m512 hty = _mm512_fmadd_ps(_mm512_loadu_ps(bx->e[1].e), _mm512_set1_ps(beam.high_g.inverse_g.y_g), _mm512_set1_ps(beam.high_g.neg_scaled_g.y_g));
    __m512 htz = _mm512_fmadd_ps(_mm512_loadu_ps(bx->e[2].e), _mm512_set1_ps(beam.high_g.inverse_g.z_g), _mm512_set1_ps(beam.high_g.neg_scaled_g.z_g));
    __m512 ltx = _mm512_fmadd_ps(_mm512_loadu_ps(bx->e[3].e), _mm512_set1_ps(beam.low_g.inverse_g.x_g), _mm512_set1_ps(beam.low_g.neg_scaled_g.x_g));
    __m512 lty = _mm512_fmadd_ps(_mm512_loadu_ps(bx->e[4].e), _mm512_set1_ps(beam.low_g.inverse_g.y_g), _mm512_set1_ps(beam.low_g.neg_scaled_g.y_g));
    __m512 ltz = _mm512_fmadd_ps(_mm512_loadu_ps(bx->e[5].e), _mm512_set1_ps(beam.low_g.inverse_g.z_g), _mm512_set1_ps(beam.low_g.neg_scaled_g.z_g));
    __m512 hgx = _mm512_set1_ps(beam.high_g.gone_g.x_g), hgy = _mm512_set1_ps(beam.high_g.gone_g.y_g), hgz = _mm512_set1_ps(beam.high_g.gone_g.z_g);
    __m512 lgx = _mm512_set1_ps(beam.low_g.gone_g.x_g), lgy = _mm512_set1_ps(beam.low_g.gone_g.y_g), lgz = _mm512_set1_ps(beam.low_g.gone_g.z_g);
    __m512 en_hi = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(htx, hgx), _mm512_min_ps(hty, hgy)), _mm512_min_ps(htz, hgz));
    __m512 ex_hi = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(htx, hgx), _mm512_max_ps(hty, hgy)), _mm512_max_ps(htz, hgz));
    __m512 en_lo = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ltx, lgx), _mm512_min_ps(lty, lgy)), _mm512_min_ps(ltz, lgz));
    __m512 ex_lo = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ltx, lgx), _mm512_max_ps(lty, lgy)), _mm512_max_ps(ltz, lgz));
    __m512 en = _mm512_max_ps(_mm512_max_ps(en_hi, en_lo), _mm512_setzero_ps());
    __m512 ex = _mm512_min_ps(_mm512_min_ps(ex_hi, ex_lo), _mm512_set1_ps(16.0f));
    *mask_out = (uint32_t)_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
#else
    uint32_t m = 0u;
    for (int l = 0; l < 16; l++) {
        float htx = bx->e[0].e[l] * beam.high_g.inverse_g.x_g + beam.high_g.neg_scaled_g.x_g;
        float hty = bx->e[1].e[l] * beam.high_g.inverse_g.y_g + beam.high_g.neg_scaled_g.y_g;
        float htz = bx->e[2].e[l] * beam.high_g.inverse_g.z_g + beam.high_g.neg_scaled_g.z_g;
        float ltx = bx->e[3].e[l] * beam.low_g.inverse_g.x_g + beam.low_g.neg_scaled_g.x_g;
        float lty = bx->e[4].e[l] * beam.low_g.inverse_g.y_g + beam.low_g.neg_scaled_g.y_g;
        float ltz = bx->e[5].e[l] * beam.low_g.inverse_g.z_g + beam.low_g.neg_scaled_g.z_g;
        float en_hi = fmaxf(fmaxf(fminf(htx, beam.high_g.gone_g.x_g), fminf(hty, beam.high_g.gone_g.y_g)), fminf(htz, beam.high_g.gone_g.z_g));
        float ex_hi = fminf(fminf(fmaxf(htx, beam.high_g.gone_g.x_g), fmaxf(hty, beam.high_g.gone_g.y_g)), fmaxf(htz, beam.high_g.gone_g.z_g));
        float en_lo = fmaxf(fmaxf(fminf(ltx, beam.low_g.gone_g.x_g), fminf(lty, beam.low_g.gone_g.y_g)), fminf(ltz, beam.low_g.gone_g.z_g));
        float ex_lo = fminf(fminf(fmaxf(ltx, beam.low_g.gone_g.x_g), fmaxf(lty, beam.low_g.gone_g.y_g)), fmaxf(ltz, beam.low_g.gone_g.z_g));
        if (fmaxf(fmaxf(en_hi, en_lo), 0.0f) < fminf(fminf(ex_hi, ex_lo), 16.0f)) m |= (1u << l);
    }
    *mask_out = m;
#endif
}

static inline void goose_beam_meet_balls16(
    BeamBox_g beam,
    BallGeom_g *row,
    gs_u32 *mask_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 rv = _mm512_loadu_ps(row->reach_g.e);
    __m512 cx = _mm512_loadu_ps(row->cx_g.e);
    __m512 cy = _mm512_loadu_ps(row->cy_g.e);
    __m512 cz = _mm512_loadu_ps(row->cz_g.e);
    __m512 htx = _mm512_fmadd_ps(_mm512_sub_ps(cx, rv), _mm512_set1_ps(beam.high_g.inverse_g.x_g), _mm512_set1_ps(beam.high_g.neg_scaled_g.x_g));
    __m512 hty = _mm512_fmadd_ps(_mm512_sub_ps(cy, rv), _mm512_set1_ps(beam.high_g.inverse_g.y_g), _mm512_set1_ps(beam.high_g.neg_scaled_g.y_g));
    __m512 htz = _mm512_fmadd_ps(_mm512_sub_ps(cz, rv), _mm512_set1_ps(beam.high_g.inverse_g.z_g), _mm512_set1_ps(beam.high_g.neg_scaled_g.z_g));
    __m512 ltx = _mm512_fmadd_ps(_mm512_add_ps(cx, rv), _mm512_set1_ps(beam.low_g.inverse_g.x_g), _mm512_set1_ps(beam.low_g.neg_scaled_g.x_g));
    __m512 lty = _mm512_fmadd_ps(_mm512_add_ps(cy, rv), _mm512_set1_ps(beam.low_g.inverse_g.y_g), _mm512_set1_ps(beam.low_g.neg_scaled_g.y_g));
    __m512 ltz = _mm512_fmadd_ps(_mm512_add_ps(cz, rv), _mm512_set1_ps(beam.low_g.inverse_g.z_g), _mm512_set1_ps(beam.low_g.neg_scaled_g.z_g));
    __m512 hgx = _mm512_set1_ps(beam.high_g.gone_g.x_g), hgy = _mm512_set1_ps(beam.high_g.gone_g.y_g), hgz = _mm512_set1_ps(beam.high_g.gone_g.z_g);
    __m512 lgx = _mm512_set1_ps(beam.low_g.gone_g.x_g), lgy = _mm512_set1_ps(beam.low_g.gone_g.y_g), lgz = _mm512_set1_ps(beam.low_g.gone_g.z_g);
    __m512 en_hi = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(htx, hgx), _mm512_min_ps(hty, hgy)), _mm512_min_ps(htz, hgz));
    __m512 ex_hi = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(htx, hgx), _mm512_max_ps(hty, hgy)), _mm512_max_ps(htz, hgz));
    __m512 en_lo = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ltx, lgx), _mm512_min_ps(lty, lgy)), _mm512_min_ps(ltz, lgz));
    __m512 ex_lo = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ltx, lgx), _mm512_max_ps(lty, lgy)), _mm512_max_ps(ltz, lgz));
    __m512 en = _mm512_max_ps(_mm512_max_ps(en_hi, en_lo), _mm512_setzero_ps());
    __m512 ex = _mm512_min_ps(_mm512_min_ps(ex_hi, ex_lo), _mm512_set1_ps(16.0f));
    *mask_out = (uint32_t)_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
#else
    uint32_t m = 0u;
    for (int l = 0; l < 16; l++) {
        float r = row->reach_g.e[l];
        float htx = (row->cx_g.e[l] - r) * beam.high_g.inverse_g.x_g + beam.high_g.neg_scaled_g.x_g;
        float hty = (row->cy_g.e[l] - r) * beam.high_g.inverse_g.y_g + beam.high_g.neg_scaled_g.y_g;
        float htz = (row->cz_g.e[l] - r) * beam.high_g.inverse_g.z_g + beam.high_g.neg_scaled_g.z_g;
        float ltx = (row->cx_g.e[l] + r) * beam.low_g.inverse_g.x_g + beam.low_g.neg_scaled_g.x_g;
        float lty = (row->cy_g.e[l] + r) * beam.low_g.inverse_g.y_g + beam.low_g.neg_scaled_g.y_g;
        float ltz = (row->cz_g.e[l] + r) * beam.low_g.inverse_g.z_g + beam.low_g.neg_scaled_g.z_g;
        float en_hi = fmaxf(fmaxf(fminf(htx, beam.high_g.gone_g.x_g), fminf(hty, beam.high_g.gone_g.y_g)), fminf(htz, beam.high_g.gone_g.z_g));
        float ex_hi = fminf(fminf(fmaxf(htx, beam.high_g.gone_g.x_g), fmaxf(hty, beam.high_g.gone_g.y_g)), fmaxf(htz, beam.high_g.gone_g.z_g));
        float en_lo = fmaxf(fmaxf(fminf(ltx, beam.low_g.gone_g.x_g), fminf(lty, beam.low_g.gone_g.y_g)), fminf(ltz, beam.low_g.gone_g.z_g));
        float ex_lo = fminf(fminf(fmaxf(ltx, beam.low_g.gone_g.x_g), fmaxf(lty, beam.low_g.gone_g.y_g)), fmaxf(ltz, beam.low_g.gone_g.z_g));
        if (fmaxf(fmaxf(en_hi, en_lo), 0.0f) < fminf(fminf(ex_hi, ex_lo), 16.0f)) m |= (1u << l);
    }
    *mask_out = m;
#endif
}

static inline void goose_lone_walk_first(
    sl_BvhNode_g nodes,
    sl_BallGeom_g balls,
    sl_BallNums_g ball_nums,
    gs_u32 top_link,
    gs_f32 fx, gs_f32 fy, gs_f32 fz,
    gs_f32 dx, gs_f32 dy, gs_f32 dz,
    gs_f32 ix, gs_f32 iy, gs_f32 iz,
    gs_f32 kx, gs_f32 ky, gs_f32 kz,
    gs_f32 *t_io,
    gs_u32 *thing_io,
    uint8_t *done_out
) {
    float stop_t = *t_io;
    uint32_t stop_thing = *thing_io;
    uint32_t st_link[64];
    float st_t[64];
    int depth = 0;
    uint32_t cur = top_link;
    int is_due = 1;
    const float graze = goose_f32_from_u32(0x2f946f1fu);
    const float wider = 3e-5f / 6.0f;

#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 vfx = _mm512_set1_ps(fx), vfy = _mm512_set1_ps(fy), vfz = _mm512_set1_ps(fz);
    const __m512 vdx = _mm512_set1_ps(dx), vdy = _mm512_set1_ps(dy), vdz = _mm512_set1_ps(dz);
    const __m512 vix = _mm512_set1_ps(ix), viy = _mm512_set1_ps(iy), viz = _mm512_set1_ps(iz);
    const __m512 vkx = _mm512_set1_ps(kx), vky = _mm512_set1_ps(ky), vkz = _mm512_set1_ps(kz);
    const __m512 vgraze = _mm512_set1_ps(graze);
#endif

    for (int step = 0; step < 1048576; step++) {
        if (is_due) {
            uint32_t kind = cur & 7u;
            if (kind == 0u) {
                int64_t ni = (int64_t)(cur >> 3);
                if (ni < nodes.len) {
                    const BvhNode_g *nd = &nodes.data[ni];
                    float ts[16];
                    uint32_t hm = 0u;
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
                    __m512 ax = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[0].e), vix, vkx);
                    __m512 bx = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[3].e), vix, vkx);
                    __m512 ay = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[1].e), viy, vky);
                    __m512 by = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[4].e), viy, vky);
                    __m512 az = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[2].e), viz, vkz);
                    __m512 bz = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[5].e), viz, vkz);
                    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                              _mm512_min_ps(_mm512_max_ps(az, bz), _mm512_set1_ps(stop_t)));
                    hm = (uint32_t)_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                    if (hm) _mm512_storeu_ps(ts, en);
#else
                    for (int l = 0; l < 16; l++) {
                        float ax = nd->boxes_g.e[0].e[l] * ix + kx, bx = nd->boxes_g.e[3].e[l] * ix + kx;
                        float ay = nd->boxes_g.e[1].e[l] * iy + ky, by = nd->boxes_g.e[4].e[l] * iy + ky;
                        float az = nd->boxes_g.e[2].e[l] * iz + kz, bz = nd->boxes_g.e[5].e[l] * iz + kz;
                        float en = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
                        float ex = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), stop_t));
                        ts[l] = en;
                        if (en < ex) hm |= (1u << l);
                    }
#endif
                    while (hm != 0u) {
                        uint32_t l = (uint32_t)__builtin_ctz(hm);
                        hm &= hm - 1u;
                        uint32_t cl = nd->links_g.e[l];
                        uint32_t ck = cl & 7u;
                        if (ck <= 4u) {
                            if (depth >= 64) { *t_io = stop_t; *thing_io = stop_thing; *done_out = 0; return; }
                            float it_t = ts[l];
                            if (depth > 0 && st_t[depth - 1] < it_t) {
                                st_link[depth] = st_link[depth - 1];
                                st_t[depth] = st_t[depth - 1];
                                st_link[depth - 1] = cl;
                                st_t[depth - 1] = it_t;
                            } else {
                                st_link[depth] = cl;
                                st_t[depth] = it_t;
                            }
                            depth++;
                        } else if (ck == 5u) {
                            if (ts[l] < stop_t) { stop_t = ts[l]; stop_thing = cl >> 3; }
                        } else if (ck == 6u) {
                            float cx = (nd->boxes_g.e[0].e[l] + nd->boxes_g.e[3].e[l]) * 0.5f;
                            float cy = (nd->boxes_g.e[1].e[l] + nd->boxes_g.e[4].e[l]) * 0.5f;
                            float cz = (nd->boxes_g.e[2].e[l] + nd->boxes_g.e[5].e[l]) * 0.5f;
                            float reach = (nd->boxes_g.e[3].e[l] - nd->boxes_g.e[0].e[l]) * 0.5f + wider;
                            float ox = cx - fx, oy = cy - fy, oz = cz - fz;
                            float mid = ox * dx + oy * dy + oz * dz;
                            float qx = ox - dx * mid, qy = oy - dy * mid, qz = oz - dz * mid;
                            float sq = reach * reach - qx * qx - qy * qy - qz * qz;
                            if (sq > graze) {
                                float half = sqrtf(sq);
                                float en = fmaxf(mid - half, 0.0f);
                                if (en < fminf(mid + half, stop_t)) { stop_t = en; stop_thing = cl >> 3; }
                            }
                        }
                    }
                }
            } else if (kind <= 4u) {
                int64_t r0 = (int64_t)(cur >> 3);
                int64_t r_end = r0 + (int64_t)kind;
                if (r_end <= balls.len && r_end <= ball_nums.len) {
                    for (int64_t ri = r0; ri < r_end; ri++) {
                        const BallGeom_g *row = &balls.data[ri];
                        float ts[16];
                        uint32_t hm = 0u;
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
                        __m512 ox = _mm512_sub_ps(_mm512_loadu_ps(row->cx_g.e), vfx);
                        __m512 oy = _mm512_sub_ps(_mm512_loadu_ps(row->cy_g.e), vfy);
                        __m512 oz = _mm512_sub_ps(_mm512_loadu_ps(row->cz_g.e), vfz);
                        __m512 mid = _mm512_fmadd_ps(oz, vdz, _mm512_fmadd_ps(oy, vdy, _mm512_mul_ps(ox, vdx)));
                        __m512 qx = _mm512_fnmadd_ps(vdx, mid, ox);
                        __m512 qy = _mm512_fnmadd_ps(vdy, mid, oy);
                        __m512 qz = _mm512_fnmadd_ps(vdz, mid, oz);
                        __m512 rv = _mm512_loadu_ps(row->reach_g.e);
                        __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_mul_ps(rv, rv))));
                        __mmask16 dk = _mm512_cmp_ps_mask(vgraze, sq, _CMP_LT_OQ);
                        if (dk) {
                            __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
                            __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
                            __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), _mm512_set1_ps(stop_t));
                            hm = (uint32_t)(dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ));
                            if (hm) _mm512_storeu_ps(ts, en);
                        }
#else
                        for (int l = 0; l < 16; l++) {
                            float ox = row->cx_g.e[l] - fx, oy = row->cy_g.e[l] - fy, oz = row->cz_g.e[l] - fz;
                            float mid = ox * dx + oy * dy + oz * dz;
                            float qx = ox - dx * mid, qy = oy - dy * mid, qz = oz - dz * mid;
                            float r = row->reach_g.e[l];
                            float sq = r * r - qx * qx - qy * qy - qz * qz;
                            if (sq > graze) {
                                float half = sqrtf(sq);
                                float en = fmaxf(mid - half, 0.0f);
                                ts[l] = en;
                                if (en < fminf(mid + half, stop_t)) hm |= (1u << l);
                            }
                        }
#endif
                        while (hm != 0u) {
                            uint32_t l = (uint32_t)__builtin_ctz(hm);
                            hm &= hm - 1u;
                            if (ts[l] < stop_t) {
                                stop_t = ts[l];
                                stop_thing = ball_nums.data[ri].nums_g.e[l];
                            }
                        }
                    }
                }
            }
        }
        if (depth == 0) {
            *t_io = stop_t;
            *thing_io = stop_thing;
            *done_out = 1;
            return;
        }
        depth--;
        cur = st_link[depth];
        is_due = st_t[depth] < stop_t;
    }
    *t_io = stop_t;
    *thing_io = stop_thing;
    *done_out = 0;
}

static inline void goose_lone_walk_any(
    sl_BvhNode_g nodes,
    sl_BallGeom_g balls,
    gs_u32 top_link,
    gs_f32 fx, gs_f32 fy, gs_f32 fz,
    gs_f32 dx, gs_f32 dy, gs_f32 dz,
    gs_f32 ix, gs_f32 iy, gs_f32 iz,
    gs_f32 kx, gs_f32 ky, gs_f32 kz,
    gs_f32 stop_t,
    uint8_t *hit_out,
    uint8_t *done_out
) {
    uint32_t st_link[64];
    float st_t[64];
    int depth = 0;
    uint32_t cur = top_link;
    int is_due = 1;
    const float graze = goose_f32_from_u32(0x2f946f1fu);
    const float wider = 3e-5f / 6.0f;

#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 vstop = _mm512_set1_ps(stop_t);
    const __m512 vfx = _mm512_set1_ps(fx), vfy = _mm512_set1_ps(fy), vfz = _mm512_set1_ps(fz);
    const __m512 vdx = _mm512_set1_ps(dx), vdy = _mm512_set1_ps(dy), vdz = _mm512_set1_ps(dz);
    const __m512 vix = _mm512_set1_ps(ix), viy = _mm512_set1_ps(iy), viz = _mm512_set1_ps(iz);
    const __m512 vkx = _mm512_set1_ps(kx), vky = _mm512_set1_ps(ky), vkz = _mm512_set1_ps(kz);
    const __m512 vgraze = _mm512_set1_ps(graze);
#endif

    for (int step = 0; step < 1048576; step++) {
        if (is_due) {
            uint32_t kind = cur & 7u;
            if (kind == 0u) {
                int64_t ni = (int64_t)(cur >> 3);
                if (ni < nodes.len) {
                    const BvhNode_g *nd = &nodes.data[ni];
                    float ts[16];
                    uint32_t hm = 0u;
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
                    __m512 ax = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[0].e), vix, vkx);
                    __m512 bx = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[3].e), vix, vkx);
                    __m512 ay = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[1].e), viy, vky);
                    __m512 by = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[4].e), viy, vky);
                    __m512 az = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[2].e), viz, vkz);
                    __m512 bz = _mm512_fmadd_ps(_mm512_loadu_ps(nd->boxes_g.e[5].e), viz, vkz);
                    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                              _mm512_min_ps(_mm512_max_ps(az, bz), vstop));
                    hm = (uint32_t)_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                    if (hm) _mm512_storeu_ps(ts, en);
#else
                    for (int l = 0; l < 16; l++) {
                        float ax = nd->boxes_g.e[0].e[l] * ix + kx, bx = nd->boxes_g.e[3].e[l] * ix + kx;
                        float ay = nd->boxes_g.e[1].e[l] * iy + ky, by = nd->boxes_g.e[4].e[l] * iy + ky;
                        float az = nd->boxes_g.e[2].e[l] * iz + kz, bz = nd->boxes_g.e[5].e[l] * iz + kz;
                        float en = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
                        float ex = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), stop_t));
                        ts[l] = en;
                        if (en < ex) hm |= (1u << l);
                    }
#endif
                    while (hm != 0u) {
                        uint32_t l = (uint32_t)__builtin_ctz(hm);
                        hm &= hm - 1u;
                        uint32_t cl = nd->links_g.e[l];
                        uint32_t ck = cl & 7u;
                        if (ck == 5u) {
                            *hit_out = 1; *done_out = 1; return;
                        } else if (ck == 6u) {
                            float cx = (nd->boxes_g.e[0].e[l] + nd->boxes_g.e[3].e[l]) * 0.5f;
                            float cy = (nd->boxes_g.e[1].e[l] + nd->boxes_g.e[4].e[l]) * 0.5f;
                            float cz = (nd->boxes_g.e[2].e[l] + nd->boxes_g.e[5].e[l]) * 0.5f;
                            float reach = (nd->boxes_g.e[3].e[l] - nd->boxes_g.e[0].e[l]) * 0.5f + wider;
                            float ox = cx - fx, oy = cy - fy, oz = cz - fz;
                            float mid = ox * dx + oy * dy + oz * dz;
                            float qx = ox - dx * mid, qy = oy - dy * mid, qz = oz - dz * mid;
                            float sq = reach * reach - qx * qx - qy * qy - qz * qz;
                            if (sq > graze) {
                                float half = sqrtf(sq);
                                if (fmaxf(mid - half, 0.0f) < fminf(mid + half, stop_t)) {
                                    *hit_out = 1; *done_out = 1; return;
                                }
                            }
                        } else if (ck <= 4u) {
                            if (depth >= 64) { *hit_out = 0; *done_out = 0; return; }
                            float it_t = ts[l];
                            if (depth > 0 && st_t[depth - 1] < it_t) {
                                st_link[depth] = st_link[depth - 1];
                                st_t[depth] = st_t[depth - 1];
                                st_link[depth - 1] = cl;
                                st_t[depth - 1] = it_t;
                            } else {
                                st_link[depth] = cl;
                                st_t[depth] = it_t;
                            }
                            depth++;
                        }
                    }
                }
            } else if (kind <= 4u) {
                int64_t r0 = (int64_t)(cur >> 3);
                int64_t r_end = r0 + (int64_t)kind;
                if (r_end <= balls.len) {
                    for (int64_t ri = r0; ri < r_end; ri++) {
                        const BallGeom_g *row = &balls.data[ri];
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
                        __m512 ox = _mm512_sub_ps(_mm512_loadu_ps(row->cx_g.e), vfx);
                        __m512 oy = _mm512_sub_ps(_mm512_loadu_ps(row->cy_g.e), vfy);
                        __m512 oz = _mm512_sub_ps(_mm512_loadu_ps(row->cz_g.e), vfz);
                        __m512 mid = _mm512_fmadd_ps(oz, vdz, _mm512_fmadd_ps(oy, vdy, _mm512_mul_ps(ox, vdx)));
                        __m512 qx = _mm512_fnmadd_ps(vdx, mid, ox);
                        __m512 qy = _mm512_fnmadd_ps(vdy, mid, oy);
                        __m512 qz = _mm512_fnmadd_ps(vdz, mid, oz);
                        __m512 rv = _mm512_loadu_ps(row->reach_g.e);
                        __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_mul_ps(rv, rv))));
                        __mmask16 dk = _mm512_cmp_ps_mask(vgraze, sq, _CMP_LT_OQ);
                        if (dk) {
                            __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
                            __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
                            __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), vstop);
                            if (dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ)) {
                                *hit_out = 1; *done_out = 1; return;
                            }
                        }
#else
                        for (int l = 0; l < 16; l++) {
                            float ox = row->cx_g.e[l] - fx, oy = row->cy_g.e[l] - fy, oz = row->cz_g.e[l] - fz;
                            float mid = ox * dx + oy * dy + oz * dz;
                            float qx = ox - dx * mid, qy = oy - dy * mid, qz = oz - dz * mid;
                            float r = row->reach_g.e[l];
                            float sq = r * r - qx * qx - qy * qy - qz * qz;
                            if (sq > graze) {
                                float half = sqrtf(sq);
                                if (fmaxf(mid - half, 0.0f) < fminf(mid + half, stop_t)) {
                                    *hit_out = 1; *done_out = 1; return;
                                }
                            }
                        }
#endif
                    }
                }
            }
        }
        if (depth == 0) { *hit_out = 0; *done_out = 1; return; }
        depth--;
        cur = st_link[depth];
        is_due = st_t[depth] < stop_t;
    }
    *hit_out = 0; *done_out = 0;
}

static inline void goose_bask_scatter16(
    Paths16_g *p,
    Rays16_g *r,
    Rays16_g *sun,
    vec3_g_f32 sun_col,
    uint8_t do_scatter,
    Turns16_g *depth_th,
    gs_f32 depth_shift,
    Turns16_g *ang_th,
    gs_f32 sc,
    gs_f32 ss
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 nx = _mm512_loadu_ps(p->normal_g.x_g.e);
    const __m512 ny = _mm512_loadu_ps(p->normal_g.y_g.e);
    const __m512 nz = _mm512_loadu_ps(p->normal_g.z_g.e);
    const __mmask16 sun_k = _mm512_cmp_ps_mask(_mm512_loadu_ps(sun->t_g.e), _mm512_set1_ps(16.0f), _CMP_NLT_UQ);
    if (sun_k) {
        __m512 cos_s = _mm512_fmadd_ps(_mm512_loadu_ps(sun->toward_g.z_g.e), nz,
                       _mm512_fmadd_ps(_mm512_loadu_ps(sun->toward_g.y_g.e), ny,
                       _mm512_mul_ps(_mm512_loadu_ps(sun->toward_g.x_g.e), nx)));
        __m512 wx = _mm512_loadu_ps(p->weight_g.x_g.e);
        __m512 wy = _mm512_loadu_ps(p->weight_g.y_g.e);
        __m512 wz = _mm512_loadu_ps(p->weight_g.z_g.e);
        __m512 lx = _mm512_loadu_ps(p->light_g.x_g.e);
        __m512 ly = _mm512_loadu_ps(p->light_g.y_g.e);
        __m512 lz = _mm512_loadu_ps(p->light_g.z_g.e);
        _mm512_storeu_ps(p->light_g.x_g.e, _mm512_mask3_fmadd_ps(wx, _mm512_mul_ps(_mm512_set1_ps(sun_col.x_g), cos_s), lx, sun_k));
        _mm512_storeu_ps(p->light_g.y_g.e, _mm512_mask3_fmadd_ps(wy, _mm512_mul_ps(_mm512_set1_ps(sun_col.y_g), cos_s), ly, sun_k));
        _mm512_storeu_ps(p->light_g.z_g.e, _mm512_mask3_fmadd_ps(wz, _mm512_mul_ps(_mm512_set1_ps(sun_col.z_g), cos_s), lz, sun_k));
    }
    if (do_scatter) {
        __mmask16 mk = (__mmask16)p->matte_g;
        __m512 vx, vy, vz;
        if (mk == 0xffff) {
            __m512 s = _mm512_add_ps(_mm512_loadu_ps(depth_th->part_g.e), _mm512_set1_ps(depth_shift));
            __mmask16 wk = _mm512_cmp_ps_mask(s, one, _CMP_GT_OQ);
            __m512 d_val = _mm512_mask_sub_ps(s, wk, s, one);
            __m512 depth = _mm512_mul_ps(two, d_val);
            __m512 rad = _mm512_sqrt_ps(_mm512_mul_ps(depth, _mm512_sub_ps(two, depth)));
            __m512 ac = _mm512_loadu_ps(ang_th->cs_g.e);
            __m512 as = _mm512_loadu_ps(ang_th->sn_g.e);
            __m512 vsc = _mm512_set1_ps(sc), vss = _mm512_set1_ps(ss);
            __m512 c = _mm512_fmsub_ps(ac, vsc, _mm512_mul_ps(as, vss));
            __m512 sn = _mm512_fmadd_ps(as, vsc, _mm512_mul_ps(ac, vss));
            vx = _mm512_fmadd_ps(rad, c, nx);
            vy = _mm512_fmadd_ps(rad, sn, ny);
            vz = _mm512_add_ps(nz, _mm512_sub_ps(one, depth));
        } else if (mk == 0) {
            __m512 rdx = _mm512_loadu_ps(r->toward_g.x_g.e);
            __m512 rdy = _mm512_loadu_ps(r->toward_g.y_g.e);
            __m512 rdz = _mm512_loadu_ps(r->toward_g.z_g.e);
            __m512 d2 = _mm512_mul_ps(two, _mm512_fmadd_ps(rdz, nz, _mm512_fmadd_ps(rdy, ny, _mm512_mul_ps(rdx, nx))));
            vx = _mm512_fnmadd_ps(nx, d2, rdx);
            vy = _mm512_fnmadd_ps(ny, d2, rdy);
            vz = _mm512_fnmadd_ps(nz, d2, rdz);
        } else {
            __m512 s = _mm512_add_ps(_mm512_loadu_ps(depth_th->part_g.e), _mm512_set1_ps(depth_shift));
            __mmask16 wk = _mm512_cmp_ps_mask(s, one, _CMP_GT_OQ);
            __m512 d_val = _mm512_mask_sub_ps(s, wk, s, one);
            __m512 depth = _mm512_mul_ps(two, d_val);
            __m512 rad = _mm512_sqrt_ps(_mm512_mul_ps(depth, _mm512_sub_ps(two, depth)));
            __m512 ac = _mm512_loadu_ps(ang_th->cs_g.e);
            __m512 as = _mm512_loadu_ps(ang_th->sn_g.e);
            __m512 vsc = _mm512_set1_ps(sc), vss = _mm512_set1_ps(ss);
            __m512 c = _mm512_fmsub_ps(ac, vsc, _mm512_mul_ps(as, vss));
            __m512 sn = _mm512_fmadd_ps(as, vsc, _mm512_mul_ps(ac, vss));
            __m512 rdx = _mm512_loadu_ps(r->toward_g.x_g.e);
            __m512 rdy = _mm512_loadu_ps(r->toward_g.y_g.e);
            __m512 rdz = _mm512_loadu_ps(r->toward_g.z_g.e);
            __m512 d2 = _mm512_mul_ps(two, _mm512_fmadd_ps(rdz, nz, _mm512_fmadd_ps(rdy, ny, _mm512_mul_ps(rdx, nx))));
            vx = _mm512_mask_blend_ps(mk, _mm512_fnmadd_ps(nx, d2, rdx), _mm512_fmadd_ps(rad, c, nx));
            vy = _mm512_mask_blend_ps(mk, _mm512_fnmadd_ps(ny, d2, rdy), _mm512_fmadd_ps(rad, sn, ny));
            vz = _mm512_mask_blend_ps(mk, _mm512_fnmadd_ps(nz, d2, rdz), _mm512_add_ps(nz, _mm512_sub_ps(one, depth)));
        }
        const __m512 lim = _mm512_set1_ps(-1.1920928955078125e-7f);
        const __m512 nudge = _mm512_set1_ps(2.384185791015625e-7f);
        __m512 ax = _mm512_mask_add_ps(vx, _mm512_cmp_ps_mask(vx, lim, _CMP_GT_OQ), vx, nudge);
        __m512 ay = _mm512_mask_add_ps(vy, _mm512_cmp_ps_mask(vy, lim, _CMP_GT_OQ), vy, nudge);
        __m512 az = _mm512_mask_add_ps(vz, _mm512_cmp_ps_mask(vz, lim, _CMP_GT_OQ), vz, nudge);
        __m512 inv_len = gs_rsqrt_nr(_mm512_fmadd_ps(az, az, _mm512_fmadd_ps(ay, ay, _mm512_mul_ps(ax, ax))));
        __m512 tx = _mm512_mul_ps(ax, inv_len);
        __m512 ty = _mm512_mul_ps(ay, inv_len);
        __m512 tz = _mm512_mul_ps(az, inv_len);
        __m512 itx = gs_rcp_nr(tx);
        __m512 ity = gs_rcp_nr(ty);
        __m512 itz = gs_rcp_nr(tz);
        _mm512_storeu_ps(r->toward_g.x_g.e, tx);
        _mm512_storeu_ps(r->toward_g.y_g.e, ty);
        _mm512_storeu_ps(r->toward_g.z_g.e, tz);
        _mm512_storeu_ps(r->inverse_g.x_g.e, itx);
        _mm512_storeu_ps(r->inverse_g.y_g.e, ity);
        _mm512_storeu_ps(r->inverse_g.z_g.e, itz);
        _mm512_storeu_ps(r->neg_scaled_g.x_g.e, _mm512_fnmadd_ps(_mm512_loadu_ps(r->from_g.x_g.e), itx, zero));
        _mm512_storeu_ps(r->neg_scaled_g.y_g.e, _mm512_fnmadd_ps(_mm512_loadu_ps(r->from_g.y_g.e), ity, zero));
        _mm512_storeu_ps(r->neg_scaled_g.z_g.e, _mm512_fnmadd_ps(_mm512_loadu_ps(r->from_g.z_g.e), itz, zero));
    }
#else
    for (int l = 0; l < 16; l++) {
        float nx = p->normal_g.x_g.e[l], ny = p->normal_g.y_g.e[l], nz = p->normal_g.z_g.e[l];
        if (!(sun->t_g.e[l] < 16.0f)) {
            float cos_s = sun->toward_g.x_g.e[l] * nx + sun->toward_g.y_g.e[l] * ny + sun->toward_g.z_g.e[l] * nz;
            p->light_g.x_g.e[l] += p->weight_g.x_g.e[l] * sun_col.x_g * cos_s;
            p->light_g.y_g.e[l] += p->weight_g.y_g.e[l] * sun_col.y_g * cos_s;
            p->light_g.z_g.e[l] += p->weight_g.z_g.e[l] * sun_col.z_g * cos_s;
        }
        if (do_scatter) {
            float s = depth_th->part_g.e[l] + depth_shift;
            float d_val = s > 1.0f ? s - 1.0f : s;
            float depth = 2.0f * d_val;
            float rad = sqrtf(depth * (2.0f - depth));
            float c = ang_th->cs_g.e[l] * sc - ang_th->sn_g.e[l] * ss;
            float sn = ang_th->sn_g.e[l] * sc + ang_th->cs_g.e[l] * ss;
            int is_m = (int)((p->matte_g >> l) & 1u);
            float rdx = r->toward_g.x_g.e[l], rdy = r->toward_g.y_g.e[l], rdz = r->toward_g.z_g.e[l];
            float d2 = 2.0f * (rdx * nx + rdy * ny + rdz * nz);
            float vx = is_m ? (nx + rad * c) : (rdx - nx * d2);
            float vy = is_m ? (ny + rad * sn) : (rdy - ny * d2);
            float vz = is_m ? (nz + (1.0f - depth)) : (rdz - nz * d2);
            float ax = vx + (vx > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
            float ay = vy + (vy > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
            float az = vz + (vz > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
            float inv_len = 1.0f / sqrtf(ax * ax + ay * ay + az * az);
            float tx = ax * inv_len, ty = ay * inv_len, tz = az * inv_len;
            float itx = 1.0f / tx, ity = 1.0f / ty, itz = 1.0f / tz;
            r->toward_g.x_g.e[l] = tx; r->toward_g.y_g.e[l] = ty; r->toward_g.z_g.e[l] = tz;
            r->inverse_g.x_g.e[l] = itx; r->inverse_g.y_g.e[l] = ity; r->inverse_g.z_g.e[l] = itz;
            r->neg_scaled_g.x_g.e[l] = -(r->from_g.x_g.e[l] * itx);
            r->neg_scaled_g.y_g.e[l] = -(r->from_g.y_g.e[l] * ity);
            r->neg_scaled_g.z_g.e[l] = -(r->from_g.z_g.e[l] * itz);
        }
    }
#endif
}

static inline BeamBox_g goose_make_beam_c(
    float flx, float fly, float flz,
    float fhx, float fhy, float fhz,
    float tlx, float tly, float tlz,
    float thx, float thy, float thz
) {
    float lix = 1.0f / tlx, liy = 1.0f / tly, liz = 1.0f / tlz;
    float hix = 1.0f / thx, hiy = 1.0f / thy, hiz = 1.0f / thz;
    BeamBox_g b;
    b.low_g.inverse_g.x_g = lix; b.low_g.inverse_g.y_g = liy; b.low_g.inverse_g.z_g = liz;
    b.low_g.neg_scaled_g.x_g = -(flx * lix); b.low_g.neg_scaled_g.y_g = -(fly * liy); b.low_g.neg_scaled_g.z_g = -(flz * liz);
    b.low_g.gone_g.x_g = -32.0f * lix; b.low_g.gone_g.y_g = -32.0f * liy; b.low_g.gone_g.z_g = -32.0f * liz;
    b.high_g.inverse_g.x_g = hix; b.high_g.inverse_g.y_g = hiy; b.high_g.inverse_g.z_g = hiz;
    b.high_g.neg_scaled_g.x_g = -(fhx * hix); b.high_g.neg_scaled_g.y_g = -(fhy * hiy); b.high_g.neg_scaled_g.z_g = -(fhz * hiz);
    b.high_g.gone_g.x_g = 32.0f * hix; b.high_g.gone_g.y_g = 32.0f * hiy; b.high_g.gone_g.z_g = 32.0f * hiz;
    return b;
}

static inline void goose_raygen_pixel(
    sl_Paths16_g paths,
    sl_Rays16_g rays,
    sl_Turns16_g dice_table,
    vec3_g_f32 cam_eye,
    vec3_g_f32 base_dir,
    vec3_g_f32 dx_step,
    vec3_g_f32 dy_step,
    gs_f32 sh0,
    gs_f32 sh1,
    BeamBox_g *eye_beam_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 far_v = _mm512_set1_ps(16.0f);
    const __m512 lim = _mm512_set1_ps(-1.1920928955078125e-7f);
    const __m512 nudge = _mm512_set1_ps(2.384185791015625e-7f);
    const __m512 vsh0 = _mm512_set1_ps(sh0), vsh1 = _mm512_set1_ps(sh1);
    const __m512 vbx = _mm512_set1_ps(base_dir.x_g), vby = _mm512_set1_ps(base_dir.y_g), vbz = _mm512_set1_ps(base_dir.z_g);
    const __m512 vdx = _mm512_set1_ps(dx_step.x_g), vdy = _mm512_set1_ps(dx_step.y_g), vdz = _mm512_set1_ps(dx_step.z_g);
    const __m512 vex = _mm512_set1_ps(dy_step.x_g), vey = _mm512_set1_ps(dy_step.y_g), vez = _mm512_set1_ps(dy_step.z_g);
    const __m512 eyex = _mm512_set1_ps(cam_eye.x_g), eyey = _mm512_set1_ps(cam_eye.y_g), eyez = _mm512_set1_ps(cam_eye.z_g);
    const __m512i z_i = _mm512_setzero_si512();
    __m512 tlx = _mm512_set1_ps(2.0f), tly = _mm512_set1_ps(2.0f), tlz = _mm512_set1_ps(2.0f);
    __m512 thx = _mm512_set1_ps(-2.0f), thy = _mm512_set1_ps(-2.0f), thz = _mm512_set1_ps(-2.0f);
    for (int k = 0; k < 16; k++) {
        Paths16_g *pk = &paths.data[k];
        Rays16_g *rk = &rays.data[k];
        _mm512_storeu_ps(pk->light_g.x_g.e, zero);
        _mm512_storeu_ps(pk->light_g.y_g.e, zero);
        _mm512_storeu_ps(pk->light_g.z_g.e, zero);
        _mm512_storeu_ps(pk->weight_g.x_g.e, one);
        _mm512_storeu_ps(pk->weight_g.y_g.e, one);
        _mm512_storeu_ps(pk->weight_g.z_g.e, one);
        _mm512_storeu_si512(rk->thing_g.e, z_i);
        __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(dice_table.data[k].part_g.e), vsh0);
        __m512 d0 = _mm512_mask_sub_ps(s0, _mm512_cmp_ps_mask(s0, one, _CMP_GT_OQ), s0, one);
        __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(dice_table.data[16 + k].part_g.e), vsh1);
        __m512 d1 = _mm512_mask_sub_ps(s1, _mm512_cmp_ps_mask(s1, one, _CMP_GT_OQ), s1, one);
        __m512 vx = _mm512_fmadd_ps(d1, vex, _mm512_fmadd_ps(d0, vdx, vbx));
        __m512 vy = _mm512_fmadd_ps(d1, vey, _mm512_fmadd_ps(d0, vdy, vby));
        __m512 vz = _mm512_fmadd_ps(d1, vez, _mm512_fmadd_ps(d0, vdz, vbz));
        __m512 ax = _mm512_mask_add_ps(vx, _mm512_cmp_ps_mask(vx, lim, _CMP_GT_OQ), vx, nudge);
        __m512 ay = _mm512_mask_add_ps(vy, _mm512_cmp_ps_mask(vy, lim, _CMP_GT_OQ), vy, nudge);
        __m512 az = _mm512_mask_add_ps(vz, _mm512_cmp_ps_mask(vz, lim, _CMP_GT_OQ), vz, nudge);
        __m512 inv_len = gs_rsqrt_nr(_mm512_fmadd_ps(az, az, _mm512_fmadd_ps(ay, ay, _mm512_mul_ps(ax, ax))));
        __m512 tx = _mm512_mul_ps(ax, inv_len);
        __m512 ty = _mm512_mul_ps(ay, inv_len);
        __m512 tz = _mm512_mul_ps(az, inv_len);
        tlx = _mm512_min_ps(tlx, tx); tly = _mm512_min_ps(tly, ty); tlz = _mm512_min_ps(tlz, tz);
        thx = _mm512_max_ps(thx, tx); thy = _mm512_max_ps(thy, ty); thz = _mm512_max_ps(thz, tz);
        __m512 itx = gs_rcp_nr(tx);
        __m512 ity = gs_rcp_nr(ty);
        __m512 itz = gs_rcp_nr(tz);
        _mm512_storeu_ps(rk->from_g.x_g.e, eyex);
        _mm512_storeu_ps(rk->from_g.y_g.e, eyey);
        _mm512_storeu_ps(rk->from_g.z_g.e, eyez);
        _mm512_storeu_ps(rk->toward_g.x_g.e, tx);
        _mm512_storeu_ps(rk->toward_g.y_g.e, ty);
        _mm512_storeu_ps(rk->toward_g.z_g.e, tz);
        _mm512_storeu_ps(rk->inverse_g.x_g.e, itx);
        _mm512_storeu_ps(rk->inverse_g.y_g.e, ity);
        _mm512_storeu_ps(rk->inverse_g.z_g.e, itz);
        _mm512_storeu_ps(rk->neg_scaled_g.x_g.e, _mm512_fnmadd_ps(eyex, itx, zero));
        _mm512_storeu_ps(rk->neg_scaled_g.y_g.e, _mm512_fnmadd_ps(eyey, ity, zero));
        _mm512_storeu_ps(rk->neg_scaled_g.z_g.e, _mm512_fnmadd_ps(eyez, itz, zero));
        _mm512_storeu_ps(rk->t_g.e, far_v);
    }
    *eye_beam_out = goose_make_beam_c(
        cam_eye.x_g, cam_eye.y_g, cam_eye.z_g,
        cam_eye.x_g, cam_eye.y_g, cam_eye.z_g,
        _mm512_reduce_min_ps(tlx), _mm512_reduce_min_ps(tly), _mm512_reduce_min_ps(tlz),
        _mm512_reduce_max_ps(thx), _mm512_reduce_max_ps(thy), _mm512_reduce_max_ps(thz)
    );
#else
    float tlx = 2.0f, tly = 2.0f, tlz = 2.0f, thx = -2.0f, thy = -2.0f, thz = -2.0f;
    for (int k = 0; k < 16; k++) {
        Paths16_g *pk = &paths.data[k];
        Rays16_g *rk = &rays.data[k];
        for (int l = 0; l < 16; l++) {
            pk->light_g.x_g.e[l] = 0.0f; pk->light_g.y_g.e[l] = 0.0f; pk->light_g.z_g.e[l] = 0.0f;
            pk->weight_g.x_g.e[l] = 1.0f; pk->weight_g.y_g.e[l] = 1.0f; pk->weight_g.z_g.e[l] = 1.0f;
            rk->thing_g.e[l] = 0u;
            float s0 = dice_table.data[k].part_g.e[l] + sh0;
            float d0 = s0 > 1.0f ? s0 - 1.0f : s0;
            float s1 = dice_table.data[16 + k].part_g.e[l] + sh1;
            float d1 = s1 > 1.0f ? s1 - 1.0f : s1;
            float vx = base_dir.x_g + dx_step.x_g * d0 + dy_step.x_g * d1;
            float vy = base_dir.y_g + dx_step.y_g * d0 + dy_step.y_g * d1;
            float vz = base_dir.z_g + dx_step.z_g * d0 + dy_step.z_g * d1;
            float ax = vx + (vx > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
            float ay = vy + (vy > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
            float az = vz + (vz > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
            float inv_len = 1.0f / sqrtf(ax * ax + ay * ay + az * az);
            float tx = ax * inv_len, ty = ay * inv_len, tz = az * inv_len;
            if (tx < tlx) tlx = tx; if (ty < tly) tly = ty; if (tz < tlz) tlz = tz;
            if (tx > thx) thx = tx; if (ty > thy) thy = ty; if (tz > thz) thz = tz;
            float itx = 1.0f / tx, ity = 1.0f / ty, itz = 1.0f / tz;
            rk->from_g.x_g.e[l] = cam_eye.x_g; rk->from_g.y_g.e[l] = cam_eye.y_g; rk->from_g.z_g.e[l] = cam_eye.z_g;
            rk->toward_g.x_g.e[l] = tx; rk->toward_g.y_g.e[l] = ty; rk->toward_g.z_g.e[l] = tz;
            rk->inverse_g.x_g.e[l] = itx; rk->inverse_g.y_g.e[l] = ity; rk->inverse_g.z_g.e[l] = itz;
            rk->neg_scaled_g.x_g.e[l] = -(cam_eye.x_g * itx);
            rk->neg_scaled_g.y_g.e[l] = -(cam_eye.y_g * ity);
            rk->neg_scaled_g.z_g.e[l] = -(cam_eye.z_g * itz);
            rk->t_g.e[l] = 16.0f;
        }
    }
    *eye_beam_out = goose_make_beam_c(cam_eye.x_g, cam_eye.y_g, cam_eye.z_g, cam_eye.x_g, cam_eye.y_g, cam_eye.z_g, tlx, tly, tlz, thx, thy, thz);
#endif
}

static inline void goose_sun_init16(
    Rays16_g *sk,
    Turns16_g *d_th,
    Turns16_g *a_th,
    vec3_g_f32 sun_center,
    gs_f32 sun_radius,
    gs_f32 sun_sh2,
    gs_f32 sun_sc3,
    gs_f32 sun_ss3,
    SunHull_g *hull
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 lim = _mm512_set1_ps(-1.1920928955078125e-7f);
    const __m512 nudge = _mm512_set1_ps(2.384185791015625e-7f);
    __m512 s = _mm512_add_ps(_mm512_loadu_ps(d_th->part_g.e), _mm512_set1_ps(sun_sh2));
    __m512 d_val = _mm512_mask_sub_ps(s, _mm512_cmp_ps_mask(s, one, _CMP_GT_OQ), s, one);
    __m512 depth = _mm512_mul_ps(two, d_val);
    __m512 rad = _mm512_sqrt_ps(_mm512_mul_ps(depth, _mm512_sub_ps(two, depth)));
    __m512 ac = _mm512_loadu_ps(a_th->cs_g.e);
    __m512 as = _mm512_loadu_ps(a_th->sn_g.e);
    __m512 vsc = _mm512_set1_ps(sun_sc3), vss = _mm512_set1_ps(sun_ss3);
    __m512 c = _mm512_fmsub_ps(ac, vsc, _mm512_mul_ps(as, vss));
    __m512 sn = _mm512_fmadd_ps(as, vsc, _mm512_mul_ps(ac, vss));
    __m512 sr = _mm512_set1_ps(sun_radius);
    __m512 rsr = _mm512_mul_ps(rad, sr);
    __m512 vx = _mm512_fmadd_ps(rsr, c, _mm512_set1_ps(sun_center.x_g));
    __m512 vy = _mm512_fmadd_ps(rsr, sn, _mm512_set1_ps(sun_center.y_g));
    __m512 vz = _mm512_fmadd_ps(_mm512_sub_ps(one, depth), sr, _mm512_set1_ps(sun_center.z_g));
    __m512 ax = _mm512_mask_add_ps(vx, _mm512_cmp_ps_mask(vx, lim, _CMP_GT_OQ), vx, nudge);
    __m512 ay = _mm512_mask_add_ps(vy, _mm512_cmp_ps_mask(vy, lim, _CMP_GT_OQ), vy, nudge);
    __m512 az = _mm512_mask_add_ps(vz, _mm512_cmp_ps_mask(vz, lim, _CMP_GT_OQ), vz, nudge);
    __m512 inv_len = gs_rsqrt_nr(_mm512_fmadd_ps(az, az, _mm512_fmadd_ps(ay, ay, _mm512_mul_ps(ax, ax))));
    __m512 tx = _mm512_mul_ps(ax, inv_len);
    __m512 ty = _mm512_mul_ps(ay, inv_len);
    __m512 tz = _mm512_mul_ps(az, inv_len);
    _mm512_storeu_ps(sk->toward_g.x_g.e, tx);
    _mm512_storeu_ps(sk->toward_g.y_g.e, ty);
    _mm512_storeu_ps(sk->toward_g.z_g.e, tz);
    _mm512_storeu_ps(sk->inverse_g.x_g.e, gs_rcp_nr(tx));
    _mm512_storeu_ps(sk->inverse_g.y_g.e, gs_rcp_nr(ty));
    _mm512_storeu_ps(sk->inverse_g.z_g.e, gs_rcp_nr(tz));
    float lox = _mm512_reduce_min_ps(tx), loy = _mm512_reduce_min_ps(ty), loz = _mm512_reduce_min_ps(tz);
    float hix = _mm512_reduce_max_ps(tx), hiy = _mm512_reduce_max_ps(ty), hiz = _mm512_reduce_max_ps(tz);
    if (lox < hull->lo_g.x_g) hull->lo_g.x_g = lox;
    if (loy < hull->lo_g.y_g) hull->lo_g.y_g = loy;
    if (loz < hull->lo_g.z_g) hull->lo_g.z_g = loz;
    if (hix > hull->hi_g.x_g) hull->hi_g.x_g = hix;
    if (hiy > hull->hi_g.y_g) hull->hi_g.y_g = hiy;
    if (hiz > hull->hi_g.z_g) hull->hi_g.z_g = hiz;
#else
    for (int l = 0; l < 16; l++) {
        float s = d_th->part_g.e[l] + sun_sh2;
        float d_val = s > 1.0f ? s - 1.0f : s;
        float depth = 2.0f * d_val;
        float rad = sqrtf(depth * (2.0f - depth));
        float c = a_th->cs_g.e[l] * sun_sc3 - a_th->sn_g.e[l] * sun_ss3;
        float sn = a_th->sn_g.e[l] * sun_sc3 + a_th->cs_g.e[l] * sun_ss3;
        float vx = sun_center.x_g + (rad * c) * sun_radius;
        float vy = sun_center.y_g + (rad * sn) * sun_radius;
        float vz = sun_center.z_g + (1.0f - depth) * sun_radius;
        float ax = vx + (vx > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
        float ay = vy + (vy > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
        float az = vz + (vz > -1.1920928955078125e-7f ? 2.384185791015625e-7f : 0.0f);
        float inv_len = 1.0f / sqrtf(ax * ax + ay * ay + az * az);
        float tx = ax * inv_len, ty = ay * inv_len, tz = az * inv_len;
        sk->toward_g.x_g.e[l] = tx; sk->toward_g.y_g.e[l] = ty; sk->toward_g.z_g.e[l] = tz;
        sk->inverse_g.x_g.e[l] = 1.0f / tx; sk->inverse_g.y_g.e[l] = 1.0f / ty; sk->inverse_g.z_g.e[l] = 1.0f / tz;
        if (tx < hull->lo_g.x_g) hull->lo_g.x_g = tx;
        if (ty < hull->lo_g.y_g) hull->lo_g.y_g = ty;
        if (tz < hull->lo_g.z_g) hull->lo_g.z_g = tz;
        if (tx > hull->hi_g.x_g) hull->hi_g.x_g = tx;
        if (ty > hull->hi_g.y_g) hull->hi_g.y_g = ty;
        if (tz > hull->hi_g.z_g) hull->hi_g.z_g = tz;
    }
#endif
}

static inline void goose_paths_escape16(
    Paths16_g *p,
    Rays16_g *r,
    vec3_g_f32 sky,
    uint8_t *any_hit_out
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 far_v = _mm512_set1_ps(16.0f);
    __m512 tv = _mm512_loadu_ps(r->t_g.e);
    __mmask16 live_k = _mm512_cmp_ps_mask(tv, zero, _CMP_GT_OQ);
    __mmask16 hit_k = live_k & _mm512_cmp_ps_mask(tv, far_v, _CMP_LT_OQ);
    __mmask16 esc_k = live_k & (~hit_k);
    if (esc_k) {
        __m512 lx = _mm512_loadu_ps(p->light_g.x_g.e);
        __m512 ly = _mm512_loadu_ps(p->light_g.y_g.e);
        __m512 lz = _mm512_loadu_ps(p->light_g.z_g.e);
        __m512 wx = _mm512_loadu_ps(p->weight_g.x_g.e);
        __m512 wy = _mm512_loadu_ps(p->weight_g.y_g.e);
        __m512 wz = _mm512_loadu_ps(p->weight_g.z_g.e);
        _mm512_storeu_ps(p->light_g.x_g.e, _mm512_mask3_fmadd_ps(wx, _mm512_set1_ps(sky.x_g), lx, esc_k));
        _mm512_storeu_ps(p->light_g.y_g.e, _mm512_mask3_fmadd_ps(wy, _mm512_set1_ps(sky.y_g), ly, esc_k));
        _mm512_storeu_ps(p->light_g.z_g.e, _mm512_mask3_fmadd_ps(wz, _mm512_set1_ps(sky.z_g), lz, esc_k));
        _mm512_storeu_ps(r->t_g.e, _mm512_mask_mov_ps(tv, esc_k, zero));
    }
    *any_hit_out = hit_k != 0;
#else
    uint32_t any_hit = 0u;
    for (int l = 0; l < 16; l++) {
        float tv = r->t_g.e[l];
        if (tv > 0.0f) {
            if (tv < 16.0f) {
                any_hit = 1u;
            } else {
                p->light_g.x_g.e[l] += p->weight_g.x_g.e[l] * sky.x_g;
                p->light_g.y_g.e[l] += p->weight_g.y_g.e[l] * sky.y_g;
                p->light_g.z_g.e[l] += p->weight_g.z_g.e[l] * sky.z_g;
                r->t_g.e[l] = 0.0f;
            }
        }
    }
    *any_hit_out = any_hit != 0u;
#endif
}

static inline BeamBox_g goose_beam_around_c(const Rays16_g *rays, uint32_t pkts) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 p2 = _mm512_set1_ps(2.0f), m2 = _mm512_set1_ps(-2.0f);
    __m512 flx = p2, fly = p2, flz = p2, fhx = m2, fhy = m2, fhz = m2;
    __m512 tlx = p2, tly = p2, tlz = p2, thx = m2, thy = m2, thz = m2;
    uint32_t p = pkts & 0xffffu;
    while (p != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(p);
        p &= p - 1u;
        const Rays16_g *r = &rays[k];
        __mmask16 live = _mm512_cmp_ps_mask(_mm512_loadu_ps(r->t_g.e), zero, _CMP_GT_OQ);
        if (!live) continue;
        __m512 fx = _mm512_loadu_ps(r->from_g.x_g.e);
        __m512 fy = _mm512_loadu_ps(r->from_g.y_g.e);
        __m512 fz = _mm512_loadu_ps(r->from_g.z_g.e);
        __m512 tx = _mm512_loadu_ps(r->toward_g.x_g.e);
        __m512 ty = _mm512_loadu_ps(r->toward_g.y_g.e);
        __m512 tz = _mm512_loadu_ps(r->toward_g.z_g.e);
        flx = _mm512_mask_min_ps(flx, live, flx, fx); fly = _mm512_mask_min_ps(fly, live, fly, fy); flz = _mm512_mask_min_ps(flz, live, flz, fz);
        fhx = _mm512_mask_max_ps(fhx, live, fhx, fx); fhy = _mm512_mask_max_ps(fhy, live, fhy, fy); fhz = _mm512_mask_max_ps(fhz, live, fhz, fz);
        tlx = _mm512_mask_min_ps(tlx, live, tlx, tx); tly = _mm512_mask_min_ps(tly, live, tly, ty); tlz = _mm512_mask_min_ps(tlz, live, tlz, tz);
        thx = _mm512_mask_max_ps(thx, live, thx, tx); thy = _mm512_mask_max_ps(thy, live, thy, ty); thz = _mm512_mask_max_ps(thz, live, thz, tz);
    }
    return goose_make_beam_c(
        _mm512_reduce_min_ps(flx), _mm512_reduce_min_ps(fly), _mm512_reduce_min_ps(flz),
        _mm512_reduce_max_ps(fhx), _mm512_reduce_max_ps(fhy), _mm512_reduce_max_ps(fhz),
        _mm512_reduce_min_ps(tlx), _mm512_reduce_min_ps(tly), _mm512_reduce_min_ps(tlz),
        _mm512_reduce_max_ps(thx), _mm512_reduce_max_ps(thy), _mm512_reduce_max_ps(thz)
    );
#else
    float flx = 2.0f, fly = 2.0f, flz = 2.0f, fhx = -2.0f, fhy = -2.0f, fhz = -2.0f;
    float tlx = 2.0f, tly = 2.0f, tlz = 2.0f, thx = -2.0f, thy = -2.0f, thz = -2.0f;
    uint32_t p = pkts & 0xffffu;
    while (p != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(p);
        p &= p - 1u;
        const Rays16_g *r = &rays[k];
        for (int l = 0; l < 16; l++) {
            if (r->t_g.e[l] > 0.0f) {
                float fx = r->from_g.x_g.e[l], fy = r->from_g.y_g.e[l], fz = r->from_g.z_g.e[l];
                float tx = r->toward_g.x_g.e[l], ty = r->toward_g.y_g.e[l], tz = r->toward_g.z_g.e[l];
                if (fx < flx) flx = fx; if (fy < fly) fly = fy; if (fz < flz) flz = fz;
                if (fx > fhx) fhx = fx; if (fy > fhy) fhy = fy; if (fz > fhz) fhz = fz;
                if (tx < tlx) tlx = tx; if (ty < tly) tly = ty; if (tz < tlz) tlz = tz;
                if (tx > thx) thx = tx; if (ty > thy) thy = ty; if (tz > thz) thz = tz;
            }
        }
    }
    return goose_make_beam_c(flx, fly, flz, fhx, fhy, fhz, tlx, tly, tlz, thx, thy, thz);
#endif
}

static inline BeamBox_g goose_beam_around_sun_c(const Rays16_g *rays, uint32_t pkts, SunHull_g hull) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 p2 = _mm512_set1_ps(2.0f), m2 = _mm512_set1_ps(-2.0f);
    __m512 flx = p2, fly = p2, flz = p2, fhx = m2, fhy = m2, fhz = m2;
    uint32_t p = pkts & 0xffffu;
    while (p != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(p);
        p &= p - 1u;
        const Rays16_g *r = &rays[k];
        __mmask16 live = _mm512_cmp_ps_mask(_mm512_loadu_ps(r->t_g.e), zero, _CMP_GT_OQ);
        if (!live) continue;
        __m512 fx = _mm512_loadu_ps(r->from_g.x_g.e);
        __m512 fy = _mm512_loadu_ps(r->from_g.y_g.e);
        __m512 fz = _mm512_loadu_ps(r->from_g.z_g.e);
        flx = _mm512_mask_min_ps(flx, live, flx, fx); fly = _mm512_mask_min_ps(fly, live, fly, fy); flz = _mm512_mask_min_ps(flz, live, flz, fz);
        fhx = _mm512_mask_max_ps(fhx, live, fhx, fx); fhy = _mm512_mask_max_ps(fhy, live, fhy, fy); fhz = _mm512_mask_max_ps(fhz, live, fhz, fz);
    }
    return goose_make_beam_c(
        _mm512_reduce_min_ps(flx), _mm512_reduce_min_ps(fly), _mm512_reduce_min_ps(flz),
        _mm512_reduce_max_ps(fhx), _mm512_reduce_max_ps(fhy), _mm512_reduce_max_ps(fhz),
        hull.lo_g.x_g, hull.lo_g.y_g, hull.lo_g.z_g,
        hull.hi_g.x_g, hull.hi_g.y_g, hull.hi_g.z_g
    );
#else
    float flx = 2.0f, fly = 2.0f, flz = 2.0f, fhx = -2.0f, fhy = -2.0f, fhz = -2.0f;
    uint32_t p = pkts & 0xffffu;
    while (p != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(p);
        p &= p - 1u;
        const Rays16_g *r = &rays[k];
        for (int l = 0; l < 16; l++) {
            if (r->t_g.e[l] > 0.0f) {
                float fx = r->from_g.x_g.e[l], fy = r->from_g.y_g.e[l], fz = r->from_g.z_g.e[l];
                if (fx < flx) flx = fx; if (fy < fly) fly = fy; if (fz < flz) flz = fz;
                if (fx > fhx) fhx = fx; if (fy > fhy) fhy = fy; if (fz > fhz) fhz = fz;
            }
        }
    }
    return goose_make_beam_c(flx, fly, flz, fhx, fhy, fhz, hull.lo_g.x_g, hull.lo_g.y_g, hull.lo_g.z_g, hull.hi_g.x_g, hull.hi_g.y_g, hull.hi_g.z_g);
#endif
}

static inline void goose_sweep_rows_first_c(
    sl_BallGeom_g balls, sl_BallNums_g ball_nums,
    uint32_t link, Rays16_g *rays, uint32_t pkts, BeamBox_g beam
) {
    int64_t r0 = (int64_t)(link >> 3);
    int64_t rc = (int64_t)(link & 7u);
    int64_t r_end = r0 + rc;
    if (rc == 0 || r0 < 0 || r_end > balls.len || r_end > ball_nums.len) return;
    uint32_t first_num = ball_nums.data[r0].nums_g.e[0];
    for (int64_t ri = r0; ri < r_end; ri++) {
        BallGeom_g *row = &balls.data[ri];
        const BallNums_g *nums = &ball_nums.data[ri];
        uint32_t bm = 0;
        goose_beam_meet_balls16(beam, row, &bm);
        bm &= 0xffffu;
        while (bm != 0u) {
            uint32_t lane = (uint32_t)__builtin_ctz(bm);
            bm &= bm - 1u;
            uint32_t raw_num = nums->nums_g.e[lane];
            if ((ri > r0 || lane > 0u) && raw_num == first_num) continue;
            float cx = row->cx_g.e[lane], cy = row->cy_g.e[lane], cz = row->cz_g.e[lane], rad = row->reach_g.e[lane];
            uint32_t pp = pkts & 0xffffu;
            while (pp != 0u) {
                uint32_t k = (uint32_t)__builtin_ctz(pp);
                pp &= pp - 1u;
                goose_ball_strike_first16(cx, cy, cz, rad, &rays[k], raw_num);
            }
        }
    }
}

static inline uint32_t goose_sweep_rows_any_c(
    sl_BallGeom_g balls, sl_BallNums_g ball_nums,
    uint32_t link, Rays16_g *rays, uint32_t pkts, BeamBox_g beam
) {
    int64_t r0 = (int64_t)(link >> 3);
    int64_t rc = (int64_t)(link & 7u);
    int64_t r_end = r0 + rc;
    if (rc == 0 || pkts == 0u || r0 < 0 || r_end > balls.len || r_end > ball_nums.len) return pkts;
    uint32_t first_num = ball_nums.data[r0].nums_g.e[0];
    for (int64_t ri = r0; ri < r_end && pkts != 0u; ri++) {
        BallGeom_g *row = &balls.data[ri];
        const BallNums_g *nums = &ball_nums.data[ri];
        uint32_t bm = 0;
        goose_beam_meet_balls16(beam, row, &bm);
        bm &= 0xffffu;
        while (bm != 0u && pkts != 0u) {
            uint32_t lane = (uint32_t)__builtin_ctz(bm);
            bm &= bm - 1u;
            uint32_t raw_num = nums->nums_g.e[lane];
            if ((ri > r0 || lane > 0u) && raw_num == first_num) continue;
            float cx = row->cx_g.e[lane], cy = row->cy_g.e[lane], cz = row->cz_g.e[lane], rad = row->reach_g.e[lane];
            uint32_t pp = pkts & 0xffffu;
            while (pp != 0u) {
                uint32_t k = (uint32_t)__builtin_ctz(pp);
                pp &= pp - 1u;
                uint8_t alive = 0;
                goose_ball_strike_any16(cx, cy, cz, rad, &rays[k], &alive);
                if (!alive) pkts &= ~(1u << k);
            }
        }
    }
    return pkts;
}

typedef struct {
    const BvhNode_g *nodes;
    int64_t nodes_len;
    const BallGeom_g *balls;
    int64_t balls_len;
    const BallNums_g *ball_nums;
    int64_t bn_len;
    Rays16_g *rays;
    BeamBox_g beam;
    int is_small_tree;
} GooseSweepCtx;

static inline uint32_t goose_beam_meet_boxes16_p(const BeamBox_g *beam, const BvhNode_g *nd) {
    uint32_t m = 0;
    goose_beam_meet_boxes16(*beam, (void *)&nd->boxes_g, &m);
    return m & 0xffffu;
}

static void goose_sweep_first_rec(const GooseSweepCtx *ctx, uint32_t node_link, uint32_t pkts) {
    pkts &= 0xffffu;
    int64_t ni = (int64_t)(node_link >> 3);
    if (pkts == 0u || ni >= ctx->nodes_len) return;
    const BvhNode_g *nd = &ctx->nodes[ni];
    uint32_t met_mask = goose_beam_meet_boxes16_p(&ctx->beam, nd);
    if (met_mask == 0u) return;

    int blk_lanes[16], bal_lanes[16], sub_lanes[16];
    int n_blk = 0, n_bal = 0, n_sub = 0;
    uint32_t mm = met_mask;
    while (mm != 0u) {
        int lane = __builtin_ctz(mm);
        mm &= mm - 1u;
        uint32_t ck = nd->links_g.e[lane] & 7u;
        if (ck == 5u) blk_lanes[n_blk++] = lane;
        else if (ck == 6u) bal_lanes[n_bal++] = lane;
        else if (ck <= 4u) sub_lanes[n_sub++] = lane;
    }

    // Packet-outer, blocks-inner: keep ray packet in 8 ZMM registers across all blocks in node!
    if (n_blk > 0) {
        uint32_t pp = pkts;
        while (pp != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(pp);
            pp &= pp - 1u;
            Rays16_g *r = &ctx->rays[k];
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
            __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
            __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
            __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
            __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
            __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
            __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
            __m512 tv = _mm512_loadu_ps(r->t_g.e);
            __m512i thv = _mm512_loadu_si512(r->thing_g.e);
            const __m512 zero = _mm512_setzero_ps();
            int dirty = 0;
            for (int bi = 0; bi < n_blk; bi++) {
                int lane = blk_lanes[bi];
                __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[0].e[lane]), ix, kx);
                __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[3].e[lane]), ix, kx);
                __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[1].e[lane]), iy, ky);
                __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[4].e[lane]), iy, ky);
                __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[2].e[lane]), iz, kz);
                __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[5].e[lane]), iz, kz);
                __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                          _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                          _mm512_min_ps(_mm512_max_ps(az, bz), tv));
                __mmask16 hk = _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                if (hk) {
                    tv = _mm512_mask_mov_ps(tv, hk, en);
                    thv = _mm512_mask_mov_epi32(thv, hk, _mm512_set1_epi32((int)(nd->links_g.e[lane] >> 3)));
                    dirty = 1;
                }
            }
            if (dirty) {
                _mm512_storeu_ps(r->t_g.e, tv);
                _mm512_storeu_si512(r->thing_g.e, thv);
            }
#else
            for (int bi = 0; bi < n_blk; bi++) {
                int lane = blk_lanes[bi];
                goose_box_strike_first16(
                    nd->boxes_g.e[0].e[lane], nd->boxes_g.e[1].e[lane], nd->boxes_g.e[2].e[lane],
                    nd->boxes_g.e[3].e[lane], nd->boxes_g.e[4].e[lane], nd->boxes_g.e[5].e[lane],
                    r, nd->links_g.e[lane] >> 3
                );
            }
#endif
        }
    }

    // Packet-outer, balls-inner: keep ray packet in ZMM registers across all single balls in node!
    if (n_bal > 0) {
        uint32_t pp = pkts;
        while (pp != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(pp);
            pp &= pp - 1u;
            Rays16_g *r = &ctx->rays[k];
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
            __m512 fx = _mm512_loadu_ps(r->from_g.x_g.e);
            __m512 fy = _mm512_loadu_ps(r->from_g.y_g.e);
            __m512 fz = _mm512_loadu_ps(r->from_g.z_g.e);
            __m512 dx = _mm512_loadu_ps(r->toward_g.x_g.e);
            __m512 dy = _mm512_loadu_ps(r->toward_g.y_g.e);
            __m512 dz = _mm512_loadu_ps(r->toward_g.z_g.e);
            __m512 tv = _mm512_loadu_ps(r->t_g.e);
            __m512i thv = _mm512_loadu_si512(r->thing_g.e);
            const __m512 zero = _mm512_setzero_ps();
            const __m512 graze = _mm512_set1_ps(goose_f32_from_u32(0x2f946f1fu));
            int dirty = 0;
            for (int bi = 0; bi < n_bal; bi++) {
                int lane = bal_lanes[bi];
                float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
                float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
                float cx = (lx + hx) * 0.5f, cy = (ly + hy) * 0.5f, cz = (lz + hz) * 0.5f;
                float reach = (hx - lx) * 0.5f + (3e-5f / 6.0f);
                __m512 ax = _mm512_sub_ps(_mm512_set1_ps(cx), fx);
                __m512 ay = _mm512_sub_ps(_mm512_set1_ps(cy), fy);
                __m512 az = _mm512_sub_ps(_mm512_set1_ps(cz), fz);
                __m512 mid = _mm512_fmadd_ps(az, dz, _mm512_fmadd_ps(ay, dy, _mm512_mul_ps(ax, dx)));
                __m512 qx = _mm512_fnmadd_ps(dx, mid, ax);
                __m512 qy = _mm512_fnmadd_ps(dy, mid, ay);
                __m512 qz = _mm512_fnmadd_ps(dz, mid, az);
                __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_set1_ps(reach * reach))));
                __mmask16 dk = _mm512_cmp_ps_mask(graze, sq, _CMP_LT_OQ);
                if (dk) {
                    __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
                    __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
                    __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), tv);
                    __mmask16 hk = dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                    if (hk) {
                        tv = _mm512_mask_mov_ps(tv, hk, en);
                        thv = _mm512_mask_mov_epi32(thv, hk, _mm512_set1_epi32((int)(nd->links_g.e[lane] >> 3)));
                        dirty = 1;
                    }
                }
            }
            if (dirty) {
                _mm512_storeu_ps(r->t_g.e, tv);
                _mm512_storeu_si512(r->thing_g.e, thv);
            }
#else
            for (int bi = 0; bi < n_bal; bi++) {
                int lane = bal_lanes[bi];
                float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
                float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
                goose_ball_strike_first16(
                    (lx + hx) * 0.5f, (ly + hy) * 0.5f, (lz + hz) * 0.5f,
                    (hx - lx) * 0.5f + (3e-5f / 6.0f), r, nd->links_g.e[lane] >> 3
                );
            }
#endif
        }
    }

    if (n_sub == 0) return;

    // Front-to-back sort of subtrees using distance from first active packet's origin!
    if (n_sub > 1) {
        uint32_t lp = (uint32_t)__builtin_ctz(pkts);
        float px = ctx->rays[lp].from_g.x_g.e[0];
        float py = ctx->rays[lp].from_g.y_g.e[0];
        float pz = ctx->rays[lp].from_g.z_g.e[0];
        float keys[16];
        for (int i = 0; i < n_sub; i++) {
            int l = sub_lanes[i];
            float gx = fmaxf(fmaxf(nd->boxes_g.e[0].e[l] - px, px - nd->boxes_g.e[3].e[l]), 0.0f);
            float gy = fmaxf(fmaxf(nd->boxes_g.e[1].e[l] - py, py - nd->boxes_g.e[4].e[l]), 0.0f);
            float gz = fmaxf(fmaxf(nd->boxes_g.e[2].e[l] - pz, pz - nd->boxes_g.e[5].e[l]), 0.0f);
            keys[i] = gx * gx + gy * gy + gz * gz;
        }
        for (int j = 1; j < n_sub; j++) {
            float kv = keys[j];
            int lv = sub_lanes[j];
            int pos = j;
            while (pos > 0 && keys[pos - 1] > kv) {
                keys[pos] = keys[pos - 1];
                sub_lanes[pos] = sub_lanes[pos - 1];
                pos--;
            }
            keys[pos] = kv;
            sub_lanes[pos] = lv;
        }
    }

    sl_BvhNode_g nodes_sl = { (BvhNode_g *)ctx->nodes, ctx->nodes_len };
    sl_BallGeom_g balls_sl = { (BallGeom_g *)ctx->balls, ctx->balls_len };
    sl_BallNums_g bn_sl = { (BallNums_g *)ctx->ball_nums, ctx->bn_len };

    uint32_t last_pkt = (uint32_t)__builtin_ctz(pkts);
    for (int si = 0; si < n_sub; si++) {
        int lane = sub_lanes[si];
        uint32_t below = nd->links_g.e[lane];
        float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
        float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
        uint32_t next_pkts = 0u;
        uint32_t probe_m = 0u;
        goose_box_meet_mask16(lx, ly, lz, hx, hy, hz, &ctx->rays[last_pkt], &probe_m);
        if (probe_m == 0xffffu) {
            next_pkts = pkts;
        } else {
            uint32_t inside = 0u;
            uint32_t hit_masks[16];
            int ray_cnt = 0;
            if (probe_m != 0u) {
                inside |= (1u << last_pkt);
                hit_masks[last_pkt] = probe_m;
                ray_cnt += __builtin_popcount(probe_m);
            }
            uint32_t pp = pkts & ~(1u << last_pkt);
            while (pp != 0u) {
                uint32_t k = (uint32_t)__builtin_ctz(pp);
                pp &= pp - 1u;
                uint32_t hm = 0u;
                goose_box_meet_mask16(lx, ly, lz, hx, hy, hz, &ctx->rays[k], &hm);
                if (hm != 0u) {
                    inside |= (1u << k);
                    hit_masks[k] = hm;
                    ray_cnt += __builtin_popcount(hm);
                }
            }
            if (inside != 0u) {
                int np = __builtin_popcount(inside);
                int many = ctx->is_small_tree ? (ray_cnt > np) : (ray_cnt > 8);
                if (many) {
                    next_pkts = inside;
                } else {
                    int gave_up = 0;
                    uint32_t hp = inside;
                    while (hp != 0u && !gave_up) {
                        uint32_t k = (uint32_t)__builtin_ctz(hp);
                        hp &= hp - 1u;
                        uint32_t hm = hit_masks[k];
                        Rays16_g *rk = &ctx->rays[k];
                        while (hm != 0u) {
                            uint32_t l = (uint32_t)__builtin_ctz(hm);
                            hm &= hm - 1u;
                            float nt = rk->t_g.e[l];
                            uint32_t nth = rk->thing_g.e[l];
                            uint8_t done = 0;
                            goose_lone_walk_first(
                                nodes_sl, balls_sl, bn_sl, below,
                                rk->from_g.x_g.e[l], rk->from_g.y_g.e[l], rk->from_g.z_g.e[l],
                                rk->toward_g.x_g.e[l], rk->toward_g.y_g.e[l], rk->toward_g.z_g.e[l],
                                rk->inverse_g.x_g.e[l], rk->inverse_g.y_g.e[l], rk->inverse_g.z_g.e[l],
                                rk->neg_scaled_g.x_g.e[l], rk->neg_scaled_g.y_g.e[l], rk->neg_scaled_g.z_g.e[l],
                                &nt, &nth, &done
                            );
                            rk->t_g.e[l] = nt;
                            rk->thing_g.e[l] = nth;
                            if (!done) { gave_up = 1; break; }
                        }
                    }
                    if (gave_up) next_pkts = pkts;
                }
            }
        }
        if (next_pkts != 0u) {
            if ((below & 7u) == 0u) {
                goose_sweep_first_rec(ctx, below, next_pkts);
            } else {
                goose_sweep_rows_first_c(balls_sl, bn_sl, below, ctx->rays, next_pkts, ctx->beam);
            }
        }
    }
}

static uint32_t goose_sweep_any_rec(const GooseSweepCtx *ctx, uint32_t node_link, uint32_t pkts) {
    pkts &= 0xffffu;
    int64_t ni = (int64_t)(node_link >> 3);
    if (pkts == 0u || ni >= ctx->nodes_len) return pkts;
    const BvhNode_g *nd = &ctx->nodes[ni];
    uint32_t met_mask = goose_beam_meet_boxes16_p(&ctx->beam, nd);
    if (met_mask == 0u) return pkts;

    int blk_lanes[16], bal_lanes[16], sub_lanes[16];
    int n_blk = 0, n_bal = 0, n_sub = 0;
    uint32_t mm = met_mask;
    while (mm != 0u) {
        int lane = __builtin_ctz(mm);
        mm &= mm - 1u;
        uint32_t ck = nd->links_g.e[lane] & 7u;
        if (ck == 5u) blk_lanes[n_blk++] = lane;
        else if (ck == 6u) bal_lanes[n_bal++] = lane;
        else if (ck <= 4u) sub_lanes[n_sub++] = lane;
    }

    if (n_blk > 0) {
        uint32_t pp = pkts;
        while (pp != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(pp);
            pp &= pp - 1u;
            Rays16_g *r = &ctx->rays[k];
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
            __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
            __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
            __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
            __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
            __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
            __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
            __m512 tv = _mm512_loadu_ps(r->t_g.e);
            const __m512 zero = _mm512_setzero_ps();
            int dirty = 0;
            for (int bi = 0; bi < n_blk; bi++) {
                int lane = blk_lanes[bi];
                __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[0].e[lane]), ix, kx);
                __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[3].e[lane]), ix, kx);
                __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[1].e[lane]), iy, ky);
                __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[4].e[lane]), iy, ky);
                __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[2].e[lane]), iz, kz);
                __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[5].e[lane]), iz, kz);
                __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                          _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                          _mm512_min_ps(_mm512_max_ps(az, bz), tv));
                __mmask16 hk = _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                if (hk) {
                    tv = _mm512_mask_mov_ps(tv, hk, zero);
                    dirty = 1;
                    if (_mm512_cmp_ps_mask(tv, zero, _CMP_GT_OQ) == 0) {
                        pkts &= ~(1u << k);
                        break;
                    }
                }
            }
            if (dirty) _mm512_storeu_ps(r->t_g.e, tv);
#else
            for (int bi = 0; bi < n_blk; bi++) {
                int lane = blk_lanes[bi];
                uint8_t alive = 0;
                goose_box_strike_any16(
                    nd->boxes_g.e[0].e[lane], nd->boxes_g.e[1].e[lane], nd->boxes_g.e[2].e[lane],
                    nd->boxes_g.e[3].e[lane], nd->boxes_g.e[4].e[lane], nd->boxes_g.e[5].e[lane],
                    r, &alive
                );
                if (!alive) { pkts &= ~(1u << k); break; }
            }
#endif
        }
    }

    if (n_bal > 0 && pkts != 0u) {
        uint32_t pp = pkts;
        while (pp != 0u) {
            uint32_t k = (uint32_t)__builtin_ctz(pp);
            pp &= pp - 1u;
            Rays16_g *r = &ctx->rays[k];
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
            __m512 fx = _mm512_loadu_ps(r->from_g.x_g.e);
            __m512 fy = _mm512_loadu_ps(r->from_g.y_g.e);
            __m512 fz = _mm512_loadu_ps(r->from_g.z_g.e);
            __m512 dx = _mm512_loadu_ps(r->toward_g.x_g.e);
            __m512 dy = _mm512_loadu_ps(r->toward_g.y_g.e);
            __m512 dz = _mm512_loadu_ps(r->toward_g.z_g.e);
            __m512 tv = _mm512_loadu_ps(r->t_g.e);
            const __m512 zero = _mm512_setzero_ps();
            const __m512 graze = _mm512_set1_ps(goose_f32_from_u32(0x2f946f1fu));
            int dirty = 0;
            for (int bi = 0; bi < n_bal; bi++) {
                int lane = bal_lanes[bi];
                float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
                float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
                float cx = (lx + hx) * 0.5f, cy = (ly + hy) * 0.5f, cz = (lz + hz) * 0.5f;
                float reach = (hx - lx) * 0.5f + (3e-5f / 6.0f);
                __m512 ax = _mm512_sub_ps(_mm512_set1_ps(cx), fx);
                __m512 ay = _mm512_sub_ps(_mm512_set1_ps(cy), fy);
                __m512 az = _mm512_sub_ps(_mm512_set1_ps(cz), fz);
                __m512 mid = _mm512_fmadd_ps(az, dz, _mm512_fmadd_ps(ay, dy, _mm512_mul_ps(ax, dx)));
                __m512 qx = _mm512_fnmadd_ps(dx, mid, ax);
                __m512 qy = _mm512_fnmadd_ps(dy, mid, ay);
                __m512 qz = _mm512_fnmadd_ps(dz, mid, az);
                __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_set1_ps(reach * reach))));
                __mmask16 dk = _mm512_cmp_ps_mask(graze, sq, _CMP_LT_OQ);
                if (dk) {
                    __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
                    __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
                    __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), tv);
                    __mmask16 hk = dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                    if (hk) {
                        tv = _mm512_mask_mov_ps(tv, hk, zero);
                        dirty = 1;
                        if (_mm512_cmp_ps_mask(tv, zero, _CMP_GT_OQ) == 0) {
                            pkts &= ~(1u << k);
                            break;
                        }
                    }
                }
            }
            if (dirty) _mm512_storeu_ps(r->t_g.e, tv);
#else
            for (int bi = 0; bi < n_bal; bi++) {
                int lane = bal_lanes[bi];
                float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
                float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
                uint8_t alive = 0;
                goose_ball_strike_any16(
                    (lx + hx) * 0.5f, (ly + hy) * 0.5f, (lz + hz) * 0.5f,
                    (hx - lx) * 0.5f + (3e-5f / 6.0f), r, &alive
                );
                if (!alive) { pkts &= ~(1u << k); break; }
            }
#endif
        }
    }

    if (n_sub == 0 || pkts == 0u) return pkts;

    if (n_sub > 1) {
        uint32_t lp = (uint32_t)__builtin_ctz(pkts);
        float px = ctx->rays[lp].from_g.x_g.e[0];
        float py = ctx->rays[lp].from_g.y_g.e[0];
        float pz = ctx->rays[lp].from_g.z_g.e[0];
        float keys[16];
        for (int i = 0; i < n_sub; i++) {
            int l = sub_lanes[i];
            float gx = fmaxf(fmaxf(nd->boxes_g.e[0].e[l] - px, px - nd->boxes_g.e[3].e[l]), 0.0f);
            float gy = fmaxf(fmaxf(nd->boxes_g.e[1].e[l] - py, py - nd->boxes_g.e[4].e[l]), 0.0f);
            float gz = fmaxf(fmaxf(nd->boxes_g.e[2].e[l] - pz, pz - nd->boxes_g.e[5].e[l]), 0.0f);
            keys[i] = gx * gx + gy * gy + gz * gz;
        }
        for (int j = 1; j < n_sub; j++) {
            float kv = keys[j];
            int lv = sub_lanes[j];
            int pos = j;
            while (pos > 0 && keys[pos - 1] > kv) {
                keys[pos] = keys[pos - 1];
                sub_lanes[pos] = sub_lanes[pos - 1];
                pos--;
            }
            keys[pos] = kv;
            sub_lanes[pos] = lv;
        }
    }

    sl_BvhNode_g nodes_sl = { (BvhNode_g *)ctx->nodes, ctx->nodes_len };
    sl_BallGeom_g balls_sl = { (BallGeom_g *)ctx->balls, ctx->balls_len };
    sl_BallNums_g bn_sl = { (BallNums_g *)ctx->ball_nums, ctx->bn_len };

    for (int si = 0; si < n_sub && pkts != 0u; si++) {
        uint32_t last_pkt = (uint32_t)__builtin_ctz(pkts);
        int lane = sub_lanes[si];
        uint32_t below = nd->links_g.e[lane];
        float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
        float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
        uint32_t next_pkts = 0u;
        uint32_t probe_m = 0u;
        goose_box_meet_mask16(lx, ly, lz, hx, hy, hz, &ctx->rays[last_pkt], &probe_m);
        if (probe_m == 0xffffu) {
            next_pkts = pkts;
        } else {
            uint32_t inside = 0u;
            uint32_t hit_masks[16];
            int ray_cnt = 0;
            if (probe_m != 0u) {
                inside |= (1u << last_pkt);
                hit_masks[last_pkt] = probe_m;
                ray_cnt += __builtin_popcount(probe_m);
            }
            uint32_t pp = pkts & ~(1u << last_pkt);
            while (pp != 0u) {
                uint32_t k = (uint32_t)__builtin_ctz(pp);
                pp &= pp - 1u;
                uint32_t hm = 0u;
                goose_box_meet_mask16(lx, ly, lz, hx, hy, hz, &ctx->rays[k], &hm);
                if (hm != 0u) {
                    inside |= (1u << k);
                    hit_masks[k] = hm;
                    ray_cnt += __builtin_popcount(hm);
                }
            }
            if (inside != 0u) {
                int np = __builtin_popcount(inside);
                int many = ctx->is_small_tree ? (ray_cnt > np) : (ray_cnt > 8);
                if (many) {
                    next_pkts = inside;
                } else {
                    int gave_up = 0;
                    uint32_t hp = inside;
                    while (hp != 0u && !gave_up) {
                        uint32_t k = (uint32_t)__builtin_ctz(hp);
                        hp &= hp - 1u;
                        uint32_t hm = hit_masks[k];
                        Rays16_g *rk = &ctx->rays[k];
                        while (hm != 0u) {
                            uint32_t l = (uint32_t)__builtin_ctz(hm);
                            hm &= hm - 1u;
                            uint8_t hit = 0, done = 0;
                            goose_lone_walk_any(
                                nodes_sl, balls_sl, below,
                                rk->from_g.x_g.e[l], rk->from_g.y_g.e[l], rk->from_g.z_g.e[l],
                                rk->toward_g.x_g.e[l], rk->toward_g.y_g.e[l], rk->toward_g.z_g.e[l],
                                rk->inverse_g.x_g.e[l], rk->inverse_g.y_g.e[l], rk->inverse_g.z_g.e[l],
                                rk->neg_scaled_g.x_g.e[l], rk->neg_scaled_g.y_g.e[l], rk->neg_scaled_g.z_g.e[l],
                                rk->t_g.e[l], &hit, &done
                            );
                            if (hit) rk->t_g.e[l] = 0.0f;
                            if (!done) { gave_up = 1; break; }
                        }
                        if (!gave_up) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
                            if (_mm512_cmp_ps_mask(_mm512_loadu_ps(rk->t_g.e), _mm512_setzero_ps(), _CMP_GT_OQ) == 0) {
                                pkts &= ~(1u << k);
                            }
#else
                            int any_live = 0;
                            for (int l = 0; l < 16; l++) {
                                if (rk->t_g.e[l] > 0.0f) { any_live = 1; break; }
                            }
                            if (!any_live) pkts &= ~(1u << k);
#endif
                        }
                    }
                    if (gave_up) next_pkts = pkts;
                }
            }
        }
        if (next_pkts != 0u) {
            uint32_t rem = ((below & 7u) == 0u)
                ? goose_sweep_any_rec(ctx, below, next_pkts)
                : goose_sweep_rows_any_c(balls_sl, bn_sl, below, ctx->rays, next_pkts, ctx->beam);
            pkts = (pkts & ~next_pkts) | rem;
        }
    }
    return pkts;
}

static inline void goose_small_tree_first(
    const BvhNode_g *nodes, int64_t nodes_len,
    uint32_t root_link, Rays16_g *rays, uint32_t pkts
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 graze = _mm512_set1_ps(goose_f32_from_u32(0x2f946f1fu));
    uint32_t pp = pkts & 0xffffu;
    while (pp != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(pp);
        pp &= pp - 1u;
        Rays16_g *r = &rays[k];
        __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
        __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
        __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
        __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
        __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
        __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
        __m512 tv = _mm512_loadu_ps(r->t_g.e);
        __m512i thv = _mm512_loadu_si512(r->thing_g.e);
        __m512 fx, fy, fz, dx, dy, dz;
        int have_orig = 0;
        int dirty = 0;
        uint32_t stk[16];
        int sp = 0;
        stk[sp++] = root_link;
        while (sp > 0) {
            uint32_t cl_node = stk[--sp];
            int64_t ni = (int64_t)(cl_node >> 3);
            if (ni >= nodes_len) continue;
            const BvhNode_g *nd = &nodes[ni];
            for (int lane = 0; lane < 16; lane++) {
                uint32_t cl = nd->links_g.e[lane];
                uint32_t ck = cl & 7u;
                if (ck == 7u) break;
                if (ck == 5u) {
                    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[0].e[lane]), ix, kx);
                    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[3].e[lane]), ix, kx);
                    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[1].e[lane]), iy, ky);
                    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[4].e[lane]), iy, ky);
                    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[2].e[lane]), iz, kz);
                    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[5].e[lane]), iz, kz);
                    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                              _mm512_min_ps(_mm512_max_ps(az, bz), tv));
                    __mmask16 hk = _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                    if (hk) {
                        tv = _mm512_mask_mov_ps(tv, hk, en);
                        thv = _mm512_mask_mov_epi32(thv, hk, _mm512_set1_epi32((int)(cl >> 3)));
                        dirty = 1;
                    }
                } else if (ck == 0u) {
                    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[0].e[lane]), ix, kx);
                    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[3].e[lane]), ix, kx);
                    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[1].e[lane]), iy, ky);
                    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[4].e[lane]), iy, ky);
                    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[2].e[lane]), iz, kz);
                    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[5].e[lane]), iz, kz);
                    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                              _mm512_min_ps(_mm512_max_ps(az, bz), tv));
                    if (_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ) && sp < 16) {
                        stk[sp++] = cl;
                    }
                } else if (ck == 6u) {
                    if (!have_orig) {
                        fx = _mm512_loadu_ps(r->from_g.x_g.e);
                        fy = _mm512_loadu_ps(r->from_g.y_g.e);
                        fz = _mm512_loadu_ps(r->from_g.z_g.e);
                        dx = _mm512_loadu_ps(r->toward_g.x_g.e);
                        dy = _mm512_loadu_ps(r->toward_g.y_g.e);
                        dz = _mm512_loadu_ps(r->toward_g.z_g.e);
                        have_orig = 1;
                    }
                    float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
                    float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
                    float cx = (lx + hx) * 0.5f, cy = (ly + hy) * 0.5f, cz = (lz + hz) * 0.5f;
                    float reach = (hx - lx) * 0.5f + (3e-5f / 6.0f);
                    __m512 ax = _mm512_sub_ps(_mm512_set1_ps(cx), fx);
                    __m512 ay = _mm512_sub_ps(_mm512_set1_ps(cy), fy);
                    __m512 az = _mm512_sub_ps(_mm512_set1_ps(cz), fz);
                    __m512 mid = _mm512_fmadd_ps(az, dz, _mm512_fmadd_ps(ay, dy, _mm512_mul_ps(ax, dx)));
                    __m512 qx = _mm512_fnmadd_ps(dx, mid, ax);
                    __m512 qy = _mm512_fnmadd_ps(dy, mid, ay);
                    __m512 qz = _mm512_fnmadd_ps(dz, mid, az);
                    __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_set1_ps(reach * reach))));
                    __mmask16 dk = _mm512_cmp_ps_mask(graze, sq, _CMP_LT_OQ);
                    if (dk) {
                        __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
                        __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
                        __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), tv);
                        __mmask16 hk = dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                        if (hk) {
                            tv = _mm512_mask_mov_ps(tv, hk, en);
                            thv = _mm512_mask_mov_epi32(thv, hk, _mm512_set1_epi32((int)(cl >> 3)));
                            dirty = 1;
                        }
                    }
                }
            }
        }
        if (dirty) {
            _mm512_storeu_ps(r->t_g.e, tv);
            _mm512_storeu_si512(r->thing_g.e, thv);
        }
    }
#else
    (void)nodes; (void)nodes_len; (void)root_link; (void)rays; (void)pkts;
#endif
}

static inline void goose_small_tree_any(
    const BvhNode_g *nodes, int64_t nodes_len,
    uint32_t root_link, Rays16_g *rays, uint32_t pkts
) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 graze = _mm512_set1_ps(goose_f32_from_u32(0x2f946f1fu));
    uint32_t pp = pkts & 0xffffu;
    while (pp != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(pp);
        pp &= pp - 1u;
        Rays16_g *r = &rays[k];
        __m512 ix = _mm512_loadu_ps(r->inverse_g.x_g.e);
        __m512 kx = _mm512_loadu_ps(r->neg_scaled_g.x_g.e);
        __m512 iy = _mm512_loadu_ps(r->inverse_g.y_g.e);
        __m512 ky = _mm512_loadu_ps(r->neg_scaled_g.y_g.e);
        __m512 iz = _mm512_loadu_ps(r->inverse_g.z_g.e);
        __m512 kz = _mm512_loadu_ps(r->neg_scaled_g.z_g.e);
        __m512 tv = _mm512_loadu_ps(r->t_g.e);
        __m512 fx, fy, fz, dx, dy, dz;
        int have_orig = 0;
        int dirty = 0;
        int all_dead = 0;
        uint32_t stk[16];
        int sp = 0;
        stk[sp++] = root_link;
        while (sp > 0 && !all_dead) {
            uint32_t cl_node = stk[--sp];
            int64_t ni = (int64_t)(cl_node >> 3);
            if (ni >= nodes_len) continue;
            const BvhNode_g *nd = &nodes[ni];
            for (int lane = 0; lane < 16; lane++) {
                uint32_t cl = nd->links_g.e[lane];
                uint32_t ck = cl & 7u;
                if (ck == 7u) break;
                if (ck == 5u) {
                    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[0].e[lane]), ix, kx);
                    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[3].e[lane]), ix, kx);
                    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[1].e[lane]), iy, ky);
                    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[4].e[lane]), iy, ky);
                    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[2].e[lane]), iz, kz);
                    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[5].e[lane]), iz, kz);
                    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                              _mm512_min_ps(_mm512_max_ps(az, bz), tv));
                    __mmask16 hk = _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                    if (hk) {
                        tv = _mm512_mask_mov_ps(tv, hk, zero);
                        dirty = 1;
                        if (_mm512_cmp_ps_mask(tv, zero, _CMP_GT_OQ) == 0) {
                            all_dead = 1;
                            break;
                        }
                    }
                } else if (ck == 0u) {
                    __m512 ax = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[0].e[lane]), ix, kx);
                    __m512 bx = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[3].e[lane]), ix, kx);
                    __m512 ay = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[1].e[lane]), iy, ky);
                    __m512 by = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[4].e[lane]), iy, ky);
                    __m512 az = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[2].e[lane]), iz, kz);
                    __m512 bz = _mm512_fmadd_ps(_mm512_set1_ps(nd->boxes_g.e[5].e[lane]), iz, kz);
                    __m512 en = _mm512_max_ps(_mm512_max_ps(_mm512_min_ps(ax, bx), _mm512_min_ps(ay, by)),
                                              _mm512_max_ps(_mm512_min_ps(az, bz), zero));
                    __m512 ex = _mm512_min_ps(_mm512_min_ps(_mm512_max_ps(ax, bx), _mm512_max_ps(ay, by)),
                                              _mm512_min_ps(_mm512_max_ps(az, bz), tv));
                    if (_mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ) && sp < 16) {
                        stk[sp++] = cl;
                    }
                } else if (ck == 6u) {
                    if (!have_orig) {
                        fx = _mm512_loadu_ps(r->from_g.x_g.e);
                        fy = _mm512_loadu_ps(r->from_g.y_g.e);
                        fz = _mm512_loadu_ps(r->from_g.z_g.e);
                        dx = _mm512_loadu_ps(r->toward_g.x_g.e);
                        dy = _mm512_loadu_ps(r->toward_g.y_g.e);
                        dz = _mm512_loadu_ps(r->toward_g.z_g.e);
                        have_orig = 1;
                    }
                    float lx = nd->boxes_g.e[0].e[lane], ly = nd->boxes_g.e[1].e[lane], lz = nd->boxes_g.e[2].e[lane];
                    float hx = nd->boxes_g.e[3].e[lane], hy = nd->boxes_g.e[4].e[lane], hz = nd->boxes_g.e[5].e[lane];
                    float cx = (lx + hx) * 0.5f, cy = (ly + hy) * 0.5f, cz = (lz + hz) * 0.5f;
                    float reach = (hx - lx) * 0.5f + (3e-5f / 6.0f);
                    __m512 ax = _mm512_sub_ps(_mm512_set1_ps(cx), fx);
                    __m512 ay = _mm512_sub_ps(_mm512_set1_ps(cy), fy);
                    __m512 az = _mm512_sub_ps(_mm512_set1_ps(cz), fz);
                    __m512 mid = _mm512_fmadd_ps(az, dz, _mm512_fmadd_ps(ay, dy, _mm512_mul_ps(ax, dx)));
                    __m512 qx = _mm512_fnmadd_ps(dx, mid, ax);
                    __m512 qy = _mm512_fnmadd_ps(dy, mid, ay);
                    __m512 qz = _mm512_fnmadd_ps(dz, mid, az);
                    __m512 sq = _mm512_fnmadd_ps(qz, qz, _mm512_fnmadd_ps(qy, qy, _mm512_fnmadd_ps(qx, qx, _mm512_set1_ps(reach * reach))));
                    __mmask16 dk = _mm512_cmp_ps_mask(graze, sq, _CMP_LT_OQ);
                    if (dk) {
                        __m512 half = _mm512_sqrt_ps(_mm512_max_ps(sq, zero));
                        __m512 en = _mm512_max_ps(_mm512_sub_ps(mid, half), zero);
                        __m512 ex = _mm512_min_ps(_mm512_add_ps(mid, half), tv);
                        __mmask16 hk = dk & _mm512_cmp_ps_mask(en, ex, _CMP_LT_OQ);
                        if (hk) {
                            tv = _mm512_mask_mov_ps(tv, hk, zero);
                            dirty = 1;
                            if (_mm512_cmp_ps_mask(tv, zero, _CMP_GT_OQ) == 0) {
                                all_dead = 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (dirty) _mm512_storeu_ps(r->t_g.e, tv);
    }
#else
    (void)nodes; (void)nodes_len; (void)root_link; (void)rays; (void)pkts;
#endif
}

static inline void goose_sweep_first_beam(
    sl_BvhNode_g nodes, sl_BallGeom_g balls, sl_BallNums_g ball_nums,
    gs_u32 root_link, sl_Rays16_g rays, gs_u32 pkts, BeamBox_g beam, uint8_t is_small_tree
) {
    GooseSweepCtx ctx = { nodes.data, nodes.len, balls.data, balls.len, ball_nums.data, ball_nums.len, rays.data, beam, (int)is_small_tree };
    goose_sweep_first_rec(&ctx, root_link, pkts);
}

static inline void goose_sweep_first_auto(
    sl_BvhNode_g nodes, sl_BallGeom_g balls, sl_BallNums_g ball_nums,
    gs_u32 root_link, sl_Rays16_g rays, gs_u32 pkts, uint8_t is_small_tree
) {
    GooseSweepCtx ctx = { nodes.data, nodes.len, balls.data, balls.len, ball_nums.data, ball_nums.len, rays.data, goose_beam_around_c(rays.data, pkts), (int)is_small_tree };
    goose_sweep_first_rec(&ctx, root_link, pkts);
}

static inline void goose_sweep_any_sun(
    sl_BvhNode_g nodes, sl_BallGeom_g balls, sl_BallNums_g ball_nums,
    gs_u32 root_link, sl_Rays16_g rays, gs_u32 pkts, SunHull_g hull, uint8_t is_small_tree
) {
    GooseSweepCtx ctx = { nodes.data, nodes.len, balls.data, balls.len, ball_nums.data, ball_nums.len, rays.data, goose_beam_around_sun_c(rays.data, pkts, hull), (int)is_small_tree };
    (void)goose_sweep_any_rec(&ctx, root_link, pkts);
}

static inline void goose_sweep_any_auto(
    sl_BvhNode_g nodes, sl_BallGeom_g balls, sl_BallNums_g ball_nums,
    gs_u32 root_link, sl_Rays16_g rays, gs_u32 pkts, uint8_t is_small_tree
) {
    GooseSweepCtx ctx = { nodes.data, nodes.len, balls.data, balls.len, ball_nums.data, ball_nums.len, rays.data, goose_beam_around_c(rays.data, pkts), (int)is_small_tree };
    (void)goose_sweep_any_rec(&ctx, root_link, pkts);
}

static inline void goose_bounce_shade(
    sl_Paths16_g paths,
    sl_Rays16_g rays,
    sl_Rays16_g suns,
    sl_Surface_g surfaces,
    sl_Turns16_g dice_table,
    vec3_g_f32 sky,
    vec3_g_f32 sun_center,
    gs_f32 sun_radius,
    gs_u32 live,
    uint8_t is_last_bounce,
    gs_i64 die_g,
    gs_f32 sh_g,
    gs_f32 sun_sh2_in,
    gs_f32 sun_sc3_in,
    gs_f32 sun_ss3_in,
    gs_u32 *suns_ready_io,
    SunHull_g *sun_hull_io,
    gs_u32 *landed_out,
    gs_u32 *sunny_out
) {
    uint32_t sr = *suns_ready_io;
    uint32_t landed = 0u, sunny = 0u;
    uint32_t lp = live & 0xffffu;
    while (lp != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(lp);
        lp &= lp - 1u;
        uint32_t kbit = 1u << k;
        uint8_t is_landed = 0, is_sun = 0;
        goose_paths_strike16_core(
            &paths.data[k], &rays.data[k], &suns.data[k], surfaces,
            &dice_table.data[die_g * 16 + k], sh_g,
            sky, (int)is_last_bounce,
            &dice_table.data[32 + k], &dice_table.data[48 + k],
            sun_center, sun_radius, sun_sh2_in, sun_sc3_in, sun_ss3_in,
            &sr, kbit, sun_hull_io,
            &is_landed, &is_sun
        );
        if (is_landed) landed |= kbit;
        if (is_sun) sunny |= kbit;
    }
    *suns_ready_io = sr;
    *landed_out = landed;
    *sunny_out = sunny;
}

static inline void goose_bounce_bask_scatter(
    sl_Paths16_g paths,
    sl_Rays16_g rays,
    sl_Rays16_g suns,
    sl_Turns16_g dice_table,
    vec3_g_f32 sun_col,
    gs_u32 landed,
    uint8_t do_scatter,
    gs_i64 die_s,
    gs_f32 sh_d,
    gs_f32 sc_a,
    gs_f32 ss_a
) {
    uint32_t spk = landed & 0xffffu;
    while (spk != 0u) {
        uint32_t k = (uint32_t)__builtin_ctz(spk);
        spk &= spk - 1u;
        goose_bask_scatter16(
            &paths.data[k], &rays.data[k], &suns.data[k], sun_col, do_scatter,
            &dice_table.data[die_s * 16 + k], sh_d,
            &dice_table.data[(die_s + 1) * 16 + k], sc_a, ss_a
        );
    }
}

static inline uint8_t goose_develop_chan(float total) {
    float tone = total / (total + 8.0f);
    return (uint8_t)(255.0f * tone + 0.5f);
}

static inline void goose_develop_pixel(sl_Paths16_g paths, Color_g *out) {
#if defined(__x86_64__) && !defined(__TINYC__) && defined(__AVX512F__)
    __m512 vr = _mm512_loadu_ps(paths.data[0].light_g.x_g.e);
    __m512 vg = _mm512_loadu_ps(paths.data[0].light_g.y_g.e);
    __m512 vb = _mm512_loadu_ps(paths.data[0].light_g.z_g.e);
    for (int k = 1; k < 16; k++) {
        vr = _mm512_add_ps(vr, _mm512_loadu_ps(paths.data[k].light_g.x_g.e));
        vg = _mm512_add_ps(vg, _mm512_loadu_ps(paths.data[k].light_g.y_g.e));
        vb = _mm512_add_ps(vb, _mm512_loadu_ps(paths.data[k].light_g.z_g.e));
    }
    out->red_g = goose_develop_chan(_mm512_reduce_add_ps(vr));
    out->green_g = goose_develop_chan(_mm512_reduce_add_ps(vg));
    out->blue_g = goose_develop_chan(_mm512_reduce_add_ps(vb));
#else
    float tr = 0.0f, tg = 0.0f, tb = 0.0f;
    for (int k = 0; k < 16; k++) {
        for (int l = 0; l < 16; l++) {
            tr += paths.data[k].light_g.x_g.e[l];
            tg += paths.data[k].light_g.y_g.e[l];
            tb += paths.data[k].light_g.z_g.e[l];
        }
    }
    out->red_g = goose_develop_chan(tr);
    out->green_g = goose_develop_chan(tg);
    out->blue_g = goose_develop_chan(tb);
#endif
}

static inline void goose_sincos_turn(gs_f32 frac, gs_f32 *c_out, gs_f32 *s_out) {
    // Exact range reduction of 2*pi*frac into [-pi/4, pi/4] + degree-7/8 minimax (< 2e-7 err, zero PLT spill).
    float qf = frac * 4.0f;
    int q = (int)floorf(qf + 0.5f);
    float x = (qf - (float)q) * 1.5707963267948966f;
    float x2 = x * x;
    float s = x * (1.0f + x2 * (-0.16666667f + x2 * (0.0083333310f + x2 * -0.0001984090f)));
    float c = 1.0f + x2 * (-0.5f + x2 * (0.041666664f + x2 * (-0.0013888867f + x2 * 0.0000248016f)));
    switch (q & 3) {
        case 0: *c_out = c;  *s_out = s;  break;
        case 1: *c_out = -s; *s_out = c;  break;
        case 2: *c_out = -c; *s_out = -s; break;
        default:*c_out = s;  *s_out = -c; break;
    }
}

static inline void goose_advise_huge(
    sl_BvhNode_g nodes, sl_BallGeom_g balls, sl_BallNums_g ball_nums, sl_Surface_g surfaces
) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nodes.len >= 4096) madvise((void *)nodes.data, (size_t)nodes.len * sizeof(BvhNode_g), MADV_HUGEPAGE);
    if (balls.len >= 8192) madvise((void *)balls.data, (size_t)balls.len * sizeof(BallGeom_g), MADV_HUGEPAGE);
    if (ball_nums.len >= 32768) madvise((void *)ball_nums.data, (size_t)ball_nums.len * sizeof(BallNums_g), MADV_HUGEPAGE);
    if (surfaces.len >= 32768) madvise((void *)surfaces.data, (size_t)surfaces.len * sizeof(Surface_g), MADV_HUGEPAGE);
#else
    (void)nodes; (void)balls; (void)ball_nums; (void)surfaces;
#endif
}

// Dynamic atomic tile work-stealing scheduler for `render_world_fast`.
static _Alignas(64) int64_t gs_rt_next_tile = 0;
static _Alignas(64) Color_g *gs_rt_dst_pixels = NULL;
static int64_t gs_rt_dst_w = 0;
static int64_t gs_rt_dst_h = 0;

static inline void goose_sched_init(sl_Color_g dst, gs_i64 w, gs_i64 h) {
    gs_rt_dst_pixels = dst.data;
    gs_rt_dst_w = w;
    gs_rt_dst_h = h;
    __atomic_store_n(&gs_rt_next_tile, 0, __ATOMIC_RELEASE);
}

static inline void goose_sched_claim(gs_i64 *tile_out) {
    *tile_out = __atomic_fetch_add(&gs_rt_next_tile, 1, __ATOMIC_RELAXED);
}

static inline void goose_sched_store(gs_i64 y, gs_i64 x0, gs_i64 count, sl_Color_g src) {
    if (y >= 0 && y < gs_rt_dst_h && x0 >= 0 && count > 0 &&
        x0 + count <= gs_rt_dst_w && src.len >= count) {
        memcpy(gs_rt_dst_pixels + y * gs_rt_dst_w + x0, src.data, (size_t)count * sizeof(Color_g));
    }
}

#endif
