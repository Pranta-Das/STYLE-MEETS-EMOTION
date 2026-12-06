#!/bin/bash
# Rebuttal ablations. Paired with exps/images/bigrun/{unstyled,styled}/ at the
# neutral emotion: identical contents, styles, seed and protocol, one flag
# changed per arm.
#   noLAB  -- style_strength=0.0   : our 3D stylization with the post-render
#             LAB transfer removed (reviewer 629A, "method without LAB transfer")
#   lg0    -- style_geometry_strength=0.0 : appearance-only stylization, no
#             FLAME identity-shape transfer (reviewer 0708, lambda_g ablation)
# bigrun used the cfg defaults style_strength=1.0, internal_appearance=1.0.
set -e
IN_DIR="new_input_image"; ST_DIR="new-style-image"
OUT="exps/images/rebuttal"; E="neutral"
export PYTHONPATH="$PYTHONPATH:."
mapfile -t CONTENT < <(ls "$IN_DIR"/* | sort)
mapfile -t STYLES  < <(ls "$ST_DIR"/*  | sort)
STYLES=("${STYLES[@]:0:7}")

run () {  # $1=image $2=dump $3=style $4..=extra flags
    local img="$1" dump="$2" style="$3"; shift 3
    CUDA_VISIBLE_DEVICES=0 ./lam_env/bin/python -m lam.launch infer.lam \
        --config configs/inference/lam-20k-8gpu.yaml \
        model_name="exps/train_lam/style_appearance_e2e_v8/model_final.pt" \
        image_input="$img" motion_seqs_dir="assets/sample_motion/export/Look_In_My_Eyes/" \
        export_video=false export_mesh=true test_sample=true \
        style_image_path="$style" style_optimize_color=true \
        style_optimize_steps=100 style_optimize_num_views=4 \
        style_track_geometry=true "$@" \
        emotion_class="$E" emotion_optimize=true \
        emotion_safety=true emotion_final_symmetry=0.5 \
        seed=42 save_img=false \
        image_dump="$dump" video_dump="${dump}_v" > /dev/null 2>&1 \
        || echo "    FAILED $img $style"
}

arm () {  # $1=name $2..=flags
    local name="$1"; shift
    local TOT=$(( ${#CONTENT[@]} * ${#STYLES[@]} )) N=0
    echo "### ARM $name ($TOT renders)  flags: $*"
    for si in "${!STYLES[@]}"; do
        for IMG in "${CONTENT[@]}"; do
            CID=$(basename "$IMG"); CID="${CID%.*}"
            N=$((N+1)); D="$OUT/$name/s$si/$E"
            [ -f "$D/$CID/stylized_preview.png" ] && continue
            echo "[$name $N/$TOT] s$si $CID"
            run "$IMG" "$D" "${STYLES[$si]}" "$@"
        done
    done
    echo "=== ARM $name done: $(find "$OUT/$name" -name stylized_preview.png | wc -l)/$TOT ==="
}

arm noLAB style_geometry_strength=1.0 style_strength=0.0
arm lg0    style_geometry_strength=0.0 style_strength=1.0
echo "### ALL ARMS COMPLETE"
