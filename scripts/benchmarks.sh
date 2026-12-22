#!/usr/bin/env bash
# Run from the repository root after building the baseline. No uploads.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=${PYTHON_BIN:-.venv/bin/python}
workers=${WORKERS:-4}
run_grid() {
  "$python_bin" -m worldstrat_realigned.benchmark --workers "$workers" --name "$@"
}
compare_grids() {
  "$python_bin" -m worldstrat_realigned.bench_compare --name "$@"
}
case "${1:-}" in
  core)
    run_grid spatial-train --limit 256 --geometry bounds refit phase ecc_translation ecc_affine sift_ransac dense_local --operator area --mapping affine
    run_grid spectral-train --limit 256 --operator area psf mtf --mapping identity mean_std affine histogram crossband local_affine
    run_grid feedback-train --limit 256 --operator area psf --mapping affine crossband histogram local_affine --feedback none additive_global ratio_global additive_smooth ratio_smooth backprojection
    run_grid adjoint-train --limit 256 --operator area --mapping affine local_affine --feedback adjoint
    run_grid multiscale-train --limit 256 --operator area adaptive psf --mapping affine regularized_histogram wide_bias multiscale
    run_grid color-train --limit 256 --operator area adaptive psf --mapping covariance_ot adaptive_affine quadratic --feedback none additive_smooth
    run_grid coarse-train --limit 256 --operator area adaptive psf --mapping coarse_affine coarse_quadratic coarse_multiscale --feedback none additive_smooth
    run_grid cubic-train --limit 256 --operator area --mapping affine multiscale --feedback none cubic_half cubic_inverse
    run_grid factorial-train --limit 64 --geometry fixed bounds ecc_translation dense_local refit --operator area adaptive psf --mapping affine multiscale histogram --feedback none backprojection
    ;;
  optional)
    run_grid superglue-train --limit 256 --geometry superglue --operator area --mapping affine local_affine
    run_grid opensr-train --limit 256 --operator opensr --mapping affine local_affine crossband histogram mean_std --feedback none backprojection
    run_grid joint-train --limit 64 --geometry fixed superglue dense_local ecc_translation --operator area opensr --mapping quadratic coarse_multiscale --feedback none backprojection
    ;;
  native)
    run_grid fusion-train --limit 256 --fusion published native_upsampled highpass_pan brovey_ratio --geometry fixed --operator area --mapping affine multiscale
    run_grid detail-train --limit 256 --fusion published native_upsampled highpass_pan brovey_ratio native_detail --geometry fixed --operator area --mapping coarse_multiscale quadratic
    run_grid ratio-train --limit 256 --fusion native_ratio --operator area --mapping coarse_multiscale quadratic
    ;;
  consistency)
    run_grid consistency-train --limit 256 --operator area psf --mapping affine local_affine --feedback none adjoint backprojection ratio_smooth --consistency
    run_grid cubic-consistency-train --limit 256 --operator area --mapping affine multiscale --feedback none cubic_half cubic_inverse --consistency
    ;;
  validation)
    for i in 0 1 2 3 4; do
      common=(--rotation "$i" --split val --limit 64)
      run_grid "confirmation-val-$i" "${common[@]}" --operator area adaptive --mapping affine local_affine histogram multiscale wide_bias adaptive_affine quadratic --feedback none backprojection
      run_grid "psf-val-$i" "${common[@]}" --operator psf --mapping affine multiscale
      run_grid "coarse-val-$i" "${common[@]}" --operator area psf --mapping coarse_affine coarse_quadratic coarse_multiscale
    done
    ;;
  compare)
    compare_grids train --runs spatial-train spectral-train feedback-train adjoint-train multiscale-train color-train coarse-train cubic-train superglue-train opensr-train fusion-train detail-train ratio-train
    compare_grids factorial --runs factorial-train joint-train
    compare_grids validation --runs confirmation-val-{0..4} psf-val-{0..4} coarse-val-{0..4}
    ;;
  examples)
    scenes=(--split train --tiles Landcover-730059 Landcover-750496 Landcover-771485 Landcover-1210235 Landcover-1568936 Landcover-322020 Landcover-975316 Landcover-864892)
    run_grid showcase-comparisons "${scenes[@]}" --operator area --mapping affine histogram multiscale --feedback none adjoint backprojection cubic_half cubic_inverse --consistency --save-targets
    run_grid showcase-shortlist "${scenes[@]}" --operator area psf --mapping coarse_multiscale quadratic --feedback none --consistency --save-targets
    ;;
  *) echo "Usage: bash scripts/benchmarks.sh {core|optional|native|consistency|validation|compare|examples}" >&2; exit 2 ;;
esac
