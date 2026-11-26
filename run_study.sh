#!/usr/bin/env bash
# =============================================================================
# run_study.sh: install what is missing and run the whole inter-observer /
# biometry study from the fetal-brain folder.
#
#   conda activate fetal
#   bash run_study.sh                         # everything
#   bash run_study.sh install                 # only install
#   bash run_study.sh agreement review figures    # chosen steps
#
# Steps (in order):
#   install            missing Python packages, patch EllipseNet for current
#                      PyTorch/NumPy, run the self-test
#   ellipsenet_train   train EllipseNet on HC18 (skipped if a model exists)
#   ellipsenet_predict skull ellipses for all DICOMs -> skull_ellipses.csv
#   hc18unet           Moritake's HC18 UNet + ellipse fit on the study images
#                      -> OOO_ellipse_params.csv
#   segmentation_net   train FCN-ResNet50 on Anna's annotations, predict the
#                      study images (skipped if the model exists)
#   agreement          ISSUE 1: pairwise Dice, STAPLE, kappa (doctors + network)
#   review             figures and hints for the problematic cases
#   casebook           casebook.pdf: one page per case with the original image,
#                      the consensus and every doctor's and the network's segmentation
#   methods            ISSUE 2: EllipseNet vs HC18-UNet vs centre of mass vs
#                      consensus axis
#   outline_check      stroke width of each doctor's outlines, and DTC/CM recomputed on
#                      the stroke's centre line and inner edge (needs hand_measurements.csv)
#   biometry_casebook  biometry_casebook.pdf: where each automatic biometry is measured,
#                      per case and observer, with the hand values (needs hand_measurements.csv)
#   overlays           biometry figures per case (EllipseNet frame)
#   figures            final figures for both issues
#
# Steps whose result already exists are skipped; FORCE=1 redoes them.
# Every step writes a log in logs/<step>.log.
# Paths can be changed with environment variables (defaults below), e.g.
#   ELLIPSENET=/other/path/ellipsenet bash run_study.sh
# =============================================================================
set -euo pipefail

FETAL="${FETAL:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
ELLIPSENET="${ELLIPSENET:-$HOME/experiments/EllipseNet-master/ellipsenet}"
STUDY="${STUDY:-Estudi compartiu expertVSnoexpert}"
ANNOT="${ANNOT:-Anotacions 2026Anna}"
DICOM="${DICOM:-Cerebel_dicom_anonim}"
HC18="${HC18:-HC18/training_set}"
NET_OUT="${NET_OUT:-StudyPredictions/fcn-resnet50}"
HAND="${HAND:-hand_measurements.csv}"
PN="${PN:-sector}"     # PN definition: sector (default), midline, median or longest (earlier)
CM="${CM:-sector}"     # CM definition: sector (default) or axis (earlier)
SECTOR_DEG="${SECTOR_DEG:-10}"   # half-angle of the sector of rays around the midline
REGION="${REGION:-interior}"   # CM and CSPV on the dark interior (default) or the whole outline (mask)
FORCE="${FORCE:-0}"

ALL_STEPS="install ellipsenet_train ellipsenet_predict hc18unet segmentation_net agreement review casebook methods outline_check biometry_casebook overlays figures"
STEPS="${*:-$ALL_STEPS}"

cd "$FETAL"
mkdir -p logs
say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
skip() { printf '   skipped: %s (FORCE=1 to redo)\n' "$*"; }
run()  { local name=$1; shift; "$@" 2>&1 | tee "logs/${name}.log"; }
need() { [ -e "$1" ] || { echo "ERROR: $1 not found ($2)"; exit 1; }; }
done_() { [ "$FORCE" != 1 ] && [ -e "$1" ]; }

step_install() {
  say "install"
  python - <<'PY'
import importlib.util, subprocess, sys
pkgs = {'pydicom': 'pydicom', 'cv2': 'opencv-python', 'skimage': 'scikit-image',
        'scipy': 'scipy', 'pandas': 'pandas', 'matplotlib': 'matplotlib',
        'gimpformats': 'gimpformats', 'pycocotools': 'pycocotools',
        'progress': 'progress', 'easydict': 'easydict', 'tensorboard': 'tensorboard',
        'numba': 'numba'}
missing = [p for m, p in pkgs.items() if importlib.util.find_spec(m) is None]
if importlib.util.find_spec('torch') is None or importlib.util.find_spec('torchvision') is None:
    sys.exit('ERROR: torch/torchvision not found. Activate the environment with PyTorch '
             '(e.g. "conda activate fetal") and run again.')
if missing:
    print('installing:', ' '.join(missing))
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
else:
    print('all Python packages present')
PY
  if [ -d "$ELLIPSENET/src" ]; then
    python patch_ellipsenet.py "$ELLIPSENET"
  else
    echo "   WARNING: EllipseNet not found at $ELLIPSENET (set ELLIPSENET=...); EllipseNet steps will fail"
  fi
  python test_fetal_biometry.py
}

step_ellipsenet_train() {
  say "ellipsenet_train"
  local model="$ELLIPSENET/exp/eldet/skull/model_best.pth"
  if done_ "$model"; then skip "$model exists"; return; fi
  need "$HC18" "HC18 training set"
  [ -d HC18_coco ] || run prepare_skull_coco python prepare_skull_coco.py "$HC18" HC18_coco --val 0.2
  (cd "$ELLIPSENET/src" && python main.py eldet --exp_id skull --dataset coco_skull \
      --data_dir "$FETAL/HC18_coco" --input_h 544 --input_w 800 \
      --iou_weight 1 --theta_weight 5 --not_rand_crop) 2>&1 | tee logs/ellipsenet_train.log
}

step_ellipsenet_predict() {
  say "ellipsenet_predict"
  if done_ skull_ellipses.csv; then skip "skull_ellipses.csv exists"; return; fi
  need "$DICOM" "DICOM folder"
  run ellipsenet_predict python predict_skull_ellipses.py --ellipsenet "$ELLIPSENET" \
      --model "$ELLIPSENET/exp/eldet/skull/model_best.pth" --dicom "$DICOM" \
      --out skull_ellipses.csv --overlay-dir skull_overlays
}

step_hc18unet() {
  say "hc18unet"
  if done_ OOO_ellipse_params.csv; then skip "OOO_ellipse_params.csv exists"; return; fi
  need "$STUDY" "study folder"
  # run in its own folder so its outputs do not overwrite anything here;
  # reuse the HC18 images already downloaded instead of downloading them again
  local first; first=$(ls -d "$STUDY"/*/ | while read -r d; do ls "$d"*.xcf >/dev/null 2>&1 && echo "$d" && break; done)
  mkdir -p hc18unet_work
  [ -e hc18unet_work/training_set ] || ln -s "$FETAL/$HC18" hc18unet_work/training_set
  (cd hc18unet_work && PYTHONPATH="$FETAL" python "$FETAL/skull_pipeline.py" "$FETAL/${first%/}") \
      2>&1 | tee logs/hc18unet.log
  cp hc18unet_work/OOO_ellipse_params.csv .
}

step_segmentation_net() {
  say "segmentation_net"
  run segmentation_net python train_test_study.py --annotations "$ANNOT" --study "$STUDY" \
      --dicom "$DICOM" --processed ProcessedDataAnna --out "$NET_OUT"
}

step_agreement() {
  say "agreement (ISSUE 1)"
  run agreement python segmentation_agreement.py "$STUDY" --out agreement_results_net --network "$NET_OUT"
}

step_review() {
  say "review of problematic cases"
  run review python review_problem_cases.py "$STUDY" --agreement agreement_results_net \
      --network "$NET_OUT" --dicom "$DICOM" --out problem_review
}

step_casebook() {
  say "casebook (one page per case)"
  run casebook python make_casebook.py "$STUDY" --network "$NET_OUT" --dicom "$DICOM" \
      --agreement agreement_results_net --out casebook.pdf
}

step_methods() {
  say "methods (ISSUE 2)"
  need skull_ellipses.csv "run the ellipsenet_predict step"
  need OOO_ellipse_params.csv "run the hc18unet step"
  run methods python compare_biometry_methods.py "$STUDY" --dicom "$DICOM" \
      --ellipsenet skull_ellipses.csv --hc18 OOO_ellipse_params.csv \
      --network "$NET_OUT" --pn "$PN" --cm "$CM" --sector-deg "$SECTOR_DEG" --region "$REGION" --out method_comparison
}

step_outline_check() {
  say "outline check (stroke width and DTC/CM on the stroke's centre line)"
  if [ ! -e "$HAND" ]; then echo "   skipped: $HAND not found"; return; fi
  run outline_check python outline_check.py "$STUDY" --dicom "$DICOM" \
      --ellipsenet skull_ellipses.csv --hc18 OOO_ellipse_params.csv --hand "$HAND" --out outline_check
}

step_biometry_casebook() {
  say "biometry casebook (one page per case)"
  if [ ! -e "$HAND" ]; then echo "   skipped: $HAND not found"; return; fi
  run biometry_casebook python make_biometry_casebook.py "$STUDY" --dicom "$DICOM" --network "$NET_OUT" \
      --ellipsenet skull_ellipses.csv --hc18 OOO_ellipse_params.csv --hand "$HAND" --pn "$PN" --cm "$CM" --sector-deg "$SECTOR_DEG" --region "$REGION" --out biometry_casebook.pdf
}

step_overlays() {
  say "biometry overlays"
  need skull_ellipses.csv "run the ellipsenet_predict step"
  run overlays python fetal_biometry.py --processed ProcessedDataAnna --ellipse-csv skull_ellipses.csv \
      --out biometry_results.csv --overlay-dir biometry_overlays
}

step_figures() {
  say "figures"
  run figures python make_figures.py --agreement agreement_results_net \
      --methods method_comparison --out figures
}

for s in $STEPS; do
  case " $ALL_STEPS " in *" $s "*) "step_$s" ;; *) echo "unknown step: $s (valid: $ALL_STEPS)"; exit 1 ;; esac
done
say "finished: $STEPS"
echo "Results: agreement_results_net/  problem_review/  casebook.pdf  method_comparison/  outline_check/  biometry_casebook.pdf  biometry_overlays/  figures/"
