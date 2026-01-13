"""
MoE-CRL Training Script

Each expert is trained INDEPENDENTLY on its corresponding domain data.

Usage:
    # First generate data (with domain labels)
    python LiLY/tools/gen_moe_dataset.py --output_dir /srv/data/lily/moe_data

    # Train all experts (one by one)
    python scripts/train_moe.py -e moe_crl -s 42

    # Train a specific expert only
    python scripts/train_moe.py -e moe_crl -s 42 --expert_id 0
"""

import os
import pwd
import yaml
import argparse
import warnings
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from LiLY.modules.moe_process import SingleExpert
from LiLY.tools.utils import load_yaml
from LiLY.datasets.moe_dataset import MoEDomainDataset

from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint

warnings.filterwarnings('ignore')


def train_single_expert(cfg, expert_id, seed, log_dir):
    """Train a single expert on its corresponding domain data"""

    print(f"\n{'='*60}")
    print(f"Training Expert {expert_id}")
    print(f"{'='*60}")

    pl.seed_everything(seed + expert_id)  # Different seed per expert

    # Load domain-specific data
    train_data = MoEDomainDataset(
        directory=cfg['ROOT'],
        dataset_name=cfg['DATASET'],
        split='train',
        domain_id=expert_id
    )
    val_data = MoEDomainDataset(
        directory=cfg['ROOT'],
        dataset_name=cfg['DATASET'],
        split='val',
        domain_id=expert_id
    )

    print(f"Expert {expert_id} - Train samples: {len(train_data)}")
    print(f"Expert {expert_id} - Val samples: {len(val_data)}")

    if len(train_data) == 0:
        print(f"Warning: No training data for expert {expert_id}, skipping...")
        return None

    train_loader = DataLoader(
        train_data,
        batch_size=cfg['VAE']['TRAIN_BS'],
        pin_memory=cfg['VAE']['PIN'],
        num_workers=cfg['VAE']['CPU'],
        drop_last=False,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=cfg['VAE']['VAL_BS'],
        pin_memory=cfg['VAE']['PIN'],
        num_workers=cfg['VAE']['CPU'],
        shuffle=False
    )

    # Initialize expert model
    expert = SingleExpert(
        input_dim=cfg['VAE']['INPUT_DIM'],
        z_dim=cfg['VAE']['LATENT_DIM'],
        lag=cfg['VAE']['LAG'],
        expert_id=expert_id,
        hidden_dim=cfg['VAE']['ENC']['HIDDEN_DIM'],
        lr=cfg['VAE']['LR'],
        beta=cfg['VAE']['BETA'],
        gamma=cfg['VAE']['GAMMA'],
        decoder_dist=cfg['VAE']['DEC']['DIST'],
        correlation=cfg['MCC']['CORR']
    )

    expert_log_dir = os.path.join(log_dir, f'expert_{expert_id}')

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=expert_log_dir,
        monitor=f'expert{expert_id}_val_loss',
        save_top_k=3,
        mode='min',
        filename=f'expert{expert_id}' + '-{epoch:02d}-{' + f'expert{expert_id}_val_loss:.4f' + '}'
    )

    early_stop_callback = EarlyStopping(
        monitor=f"expert{expert_id}_val_loss",
        min_delta=0.001,
        patience=30,
        verbose=True,
        mode="min"
    )

    # Trainer
    trainer = pl.Trainer(
        default_root_dir=expert_log_dir,
        accelerator='gpu' if cfg['VAE']['GPU'] else 'cpu',
        devices=cfg['VAE']['GPU'] if cfg['VAE']['GPU'] else 1,
        val_check_interval=cfg['MCC']['FREQ'],
        max_epochs=cfg['VAE']['EPOCHS'],
        callbacks=[checkpoint_callback, early_stop_callback]
    )

    # Train
    trainer.fit(expert, train_loader, val_loader)

    print(f"\nExpert {expert_id} training complete!")
    print(f"Best checkpoint: {checkpoint_callback.best_model_path}")

    return checkpoint_callback.best_model_path


def main(args):
    assert args.exp is not None, "FATAL: You must specify an exp config file (e.g., moe_crl)"

    current_user = pwd.getpwuid(os.getuid()).pw_name
    script_dir = os.path.dirname(__file__)
    rel_path = os.path.join('../LiLY/configs', '%s.yaml' % args.exp)
    abs_file_path = os.path.join(script_dir, rel_path)
    cfg = load_yaml(abs_file_path)

    print("######### Configuration #########")
    print(yaml.dump(cfg, default_flow_style=False))
    print("#################################")

    n_experts = cfg['VAE']['N_EXPERTS']
    log_dir = os.path.join(cfg["LOG"], current_user, args.exp)

    # Determine which experts to train
    if args.expert_id is not None:
        expert_ids = [args.expert_id]
    else:
        expert_ids = list(range(n_experts))

    print(f"\nWill train {len(expert_ids)} expert(s): {expert_ids}")

    # Train each expert
    checkpoints = {}
    for expert_id in expert_ids:
        ckpt_path = train_single_expert(cfg, expert_id, args.seed, log_dir)
        if ckpt_path:
            checkpoints[expert_id] = ckpt_path

    # Save checkpoint paths
    ckpt_list_path = os.path.join(log_dir, 'expert_checkpoints.yaml')
    os.makedirs(log_dir, exist_ok=True)
    with open(ckpt_list_path, 'w') as f:
        yaml.dump(checkpoints, f)

    print(f"\n{'='*60}")
    print("All experts trained!")
    print(f"Checkpoint list saved to: {ckpt_list_path}")
    print(f"{'='*60}")

    for expert_id, ckpt in checkpoints.items():
        print(f"  Expert {expert_id}: {ckpt}")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="MoE-CRL Training")

    argparser.add_argument(
        '-e', '--exp',
        type=str,
        default='moe_crl',
        help='Config file name (without .yaml)'
    )

    argparser.add_argument(
        '-s', '--seed',
        type=int,
        default=42,
        help='Random seed'
    )

    argparser.add_argument(
        '--expert_id',
        type=int,
        default=None,
        help='Train only this expert (default: train all)'
    )

    args = argparser.parse_args()
    main(args)
