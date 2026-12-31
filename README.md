# QUORUM: range-budgeted expert audits for field spray decisions

Code for the paper "QUORUM: Range-Budgeted Expert Audits for Anytime-Valid Field Spray Decisions from Biased Leaf Lesion Segmentation".

A scout photographs `m` leaves at each random stop, a frozen segmentation network predicts severity, and an expert masks one leaf chosen by an audit law that keeps the corrected stop score inside `[-L, 1+U]`. Two e-processes then decide: treat, do not treat, or continue.

## Files

| File | Purpose |
|---|---|
| `core.py` | Audit law, recalibration, range split, bets and decision rule |
| `baselines.py` | Comparison rules |
| `fields.py` | Field replay from plot-by-leaf severity records |
| `exp.py` | All field experiments, one stage per result file |
| `prep.py`, `train.py`, `bank.py` | Mask rasterisation, segmenter training, error bank |
| `figs.py`, `fig_arch.py` | Figures |
| `test_quorum.py` | Checks of range, unbiasedness and error control, no data needed |
| `config.json` | Settings selected on the tuning collection |
| `bank.npz` | True and predicted severity, Dice and leaf IoU of the held-out images |
| `res_*.json` | Results reported in the paper |

## Quick start

    pip install -r requirements.txt
    python test_quorum.py

## Data (not redistributed)

1. Leaf images and masks: https://doi.org/10.5281/zenodo.23941775 (CC BY-SA 4.0; images from PlantVillage)
2. Bread wheat records: https://doi.org/10.5061/dryad.171q4. Place `Output_c1_c3.csv` in `data/karisto/`
3. Durum wheat records: https://doi.org/10.5061/dryad.r2280gbb5. Place the `20*_Output_final_flag*.xls` files in `data/durum/out/`
4. Encoder weights: `mobilenetv3_large_100.ra_in1k` in safetensors format from the timm collection, saved here as `mobilenetv3_large_100.safetensors`

## Full reproduction

`bank.npz` is included, so steps 1 and 2 are needed only to retrain the networks.

    # 1. rasterise masks
    python prep.py data/Train_Validation.tar train data/train.npz
    python prep.py data/Test1.tar test1 data/test1.npz
    python prep.py data/t2.tar test2 data/test2.npz

    # 2. train: kind, excluded crop, epochs, output name (see the end of train.py)
    mkdir -p models
    python train.py mnv3 none 7 models/all.pt 2
    python train.py mnv3 Tomato 5 models/noTomato.pt 2
    python train.py mnv3 Potato 5 models/noPotato.pt 2
    python train.py tiny none 5 models/tiny.pt 2
    python bank.py

    # 3. field experiments (run main before stats; run time by itself)
    python exp.py main validity segreg ablation abl2 sens fail image icc cost stats
    python exp.py time

    # 4. figures
    python figs.py

`python exp.py tune` rewrites `config.json`. Everything runs on a CPU.

## Notes

Field severities and segmentation errors are real but were measured on different plants, so stop counts should be confirmed in a field trial. Validity needs randomly located stops, audit probabilities recorded before masking, and unbiased expert masks.
