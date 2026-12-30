// Goose GPU AnTT-Verified Exact Division-Free 3D Euclidean Distance Transform
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL, zero host sync across all 3 passes).

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import edt_3d_shaders;

fn main() {
    let n: i64 = 128;
    let total = n * n * n;

    var mask_u32: u32[>..] = [];
    mask_u32.resize(total, 0);
    var out_d2: u32[>..] = [];
    out_d2.resize(total, 0);

    var rng: u64 = 0xD1B54A32D192ED03;
    var cx: i64[24] = [0; 24];
    var cy: i64[24] = [0; 24];
    var cz: i64[24] = [0; 24];
    var cr2: i64[24] = [0; 24];
    for s in 0..24 {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        cx[s] = (((rng >> 33) & 0xFFFF) as i64) % n;
        rng = rng * 6364136223846793005 + 1442695040888963407;
        cy[s] = (((rng >> 33) & 0xFFFF) as i64) % n;
        rng = rng * 6364136223846793005 + 1442695040888963407;
        cz[s] = (((rng >> 33) & 0xFFFF) as i64) % n;
        rng = rng * 6364136223846793005 + 1442695040888963407;
        let rad = (n / 16) + ((((rng >> 33) & 0xFFFF) as i64) % (n / 16 + 1));
        cr2[s] = rad * rad;
    }

    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                var hit: u32 = 0;
                for s in 0..24 {
                    let dx = x - cx[s];
                    let dy = y - cy[s];
                    let dz = z - cz[s];
                    if dx * dx + dy * dy + dz * dz <= cr2[s] {
                        hit = 1;
                        break;
                    }
                }
                mask_u32[(z * n + y) * n + x] = hit;
            }
        }
    }

    vk_init();

    let b_mask = vk_buf_create(total * 4);
    let b_a    = vk_buf_create(total * 4);
    let b_b    = vk_buf_create(total * 4);
    vk_upload_u32(b_mask, mask_u32);

    let p_x = vk_pipe_create(SHADER_EDT_PASS_X_GPU, 1, 1);
    let ro_x: i64[1] = [b_mask];
    let rw_x: i64[1] = [b_a];
    vk_pipe_bind(p_x, ro_x, rw_x);

    let p_y = vk_pipe_create(SHADER_EDT_PASS_Y_GPU, 1, 1);
    let ro_y: i64[1] = [b_a];
    let rw_y: i64[1] = [b_b];
    vk_pipe_bind(p_y, ro_y, rw_y);

    let p_z = vk_pipe_create(SHADER_EDT_PASS_Z_GPU, 1, 1);
    let ro_z: i64[1] = [b_b];
    let rw_z: i64[1] = [b_a];
    vk_pipe_bind(p_z, ro_z, rw_z);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 16 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_x, 512, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_y, 512, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_z, 512, 1, 1); vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_u32(b_a, out_d2);
            var d2_sum: i64 = 0;
            var max_d2: i64 = 0;
            for i in 0..total {
                let v = out_d2[i] as i64;
                d2_sum = d2_sum + v;
                if v > max_d2 { max_d2 = v; }
            }
            print("Goose GPU Exact 3D EDT verify: d2_sum=", d2_sum, " max_d2=", max_d2, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..8 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 16.0;
                if ms < best_ms { best_ms = ms; }
            }
            let gvox = total / (best_ms * 1.0e6);
            print("Goose GPU Exact 3D EDT (128^3): ", best_ms, " ms/vol | ", gvox, " G vox/s\n");
        }
    }

    vk_shutdown();
}
