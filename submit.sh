#!/bin/bash
#SBATCH --job-name=embed_comp
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=82G

cd "$TMPDIR" || exit 1
echo "Job $SLURM_JOB_ID running on $(hostname)"

cp -r $HOME/projects/embed_comp/src ./ 2>/dev/null || true
cp -r $HOME/projects/embed_comp/scripts ./ 2>/dev/null || true
cp -r $HOME/projects/embed_comp/models ./ 2>/dev/null || true
cp -r $HOME/projects/embed_comp/datasets ./ 2>/dev/null || true
cp $HOME/containers/embed_comp.sif ./
mkdir -p ./results

apptainer exec --nv ./embed_comp.sif bash -c "python3 src/train.py --method learned_v2  --train_dataset_path datasets/processed/train_triplets_v2.jsonl  --output results/learned_v2_exp3 "

/bin/cp -rf ./results/* $HOME/projects/embed_comp/results/ 2>/dev/null || true
mkdir -p $HOME/projects/embed_comp/datasets/processed/
/bin/cp -rf ./datasets/processed/* $HOME/projects/embed_comp/datasets/processed/ 2>/dev/null || true
echo "Job completed at $(date)"
