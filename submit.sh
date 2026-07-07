#!/bin/bash
#SBATCH --job-name=embed_comp
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

cd "$TMPDIR" || exit 1
echo "Job $SLURM_JOB_ID running on $(hostname)"

cp -r $HOME/projects/embed_comp/src ./ 2>/dev/null || true
cp -r $HOME/projects/embed_comp/models ./ 2>/dev/null || true
cp -r $HOME/projects/embed_comp/datasets ./ 2>/dev/null || true
cp $HOME/containers/embed_comp.sif ./
mkdir -p ./results

apptainer exec --nv ./embed_comp.sif python3 src/train.py --model_name jinaai/jina-embeddings-v3 --model_path models/jina-embeddings-v3 --output ./results/jv3

cp -r ./results/* $HOME/projects/embed_comp/results/ || true
echo "Job completed at $(date)"
