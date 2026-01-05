"""
MoE-CRL Training Script

Usage:
    # First generate data
    python LiLY/tools/gen_moe_dataset.py --output_dir /srv/data/lily/data

    # Then train
    python scripts/train_moe.py -e moe_crl -s 42

    # With weight supervision
    python scripts/train_moe.py -e moe_crl -s 42 --weight_sup 0.1
"""

import os
import pwd
import yaml
import argparse
import warnings
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split

from LiLY.modules.moe_process import MoEProcess
from LiLY.tools.utils import load_yaml
from LiLY.datasets.moe_dataset import MoEDataset

from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint

warnings.filterwarnings('ignore')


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

    pl.seed_everything(args.seed)

    # Load datasets
    train_data = MoEDataset(
        directory=cfg['ROOT'],
        dataset_name=cfg['DATASET'],
        split='train'
    )
    val_data = MoEDataset(
        directory=cfg['ROOT'],
        dataset_name=cfg['DATASET'],
        split='val'
    )

    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")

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

    # Override weight supervision from command line if provided
    weight_sup = args.weight_sup if args.weight_sup is not None else cfg['VAE'].get('WEIGHT_SUP', 0.0)

    # Initialize model
    model = MoEProcess(
        input_dim=cfg['VAE']['INPUT_DIM'],
        length=cfg['VAE']['LENGTH'],
        z_dim=cfg['VAE']['LATENT_DIM'],
        lag=cfg['VAE']['LAG'],
        n_experts=cfg['VAE']['N_EXPERTS'],
        hidden_dim=cfg['VAE']['ENC']['HIDDEN_DIM'],
        lr=cfg['VAE']['LR'],
        beta=cfg['VAE']['BETA'],
        gamma=cfg['VAE']['GAMMA'],
        weight_supervision=weight_sup,
        decoder_dist=cfg['VAE']['DEC']['DIST'],
        correlation=cfg['MCC']['CORR']
    )

    print(f"\nModel initialized with {cfg['VAE']['N_EXPERTS']} experts")
    print(f"Weight supervision: {weight_sup}")

    log_dir = os.path.join(cfg["LOG"], current_user, args.exp)

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor='val_mcc',
        save_top_k=3,
        mode='max',
        filename='moe-{epoch:02d}-{val_mcc:.4f}'
    )

    early_stop_callback = EarlyStopping(
        monitor="val_mcc",
        min_delta=0.001,
        patience=30,
        verbose=True,
        mode="max"
    )

    # Trainer
    trainer = pl.Trainer(
        default_root_dir=log_dir,
        accelerator='gpu' if cfg['VAE']['GPU'] else 'cpu',
        devices=cfg['VAE']['GPU'] if cfg['VAE']['GPU'] else 1,
        val_check_interval=cfg['MCC']['FREQ'],
        max_epochs=cfg['VAE']['EPOCHS'],
        callbacks=[checkpoint_callback, early_stop_callback]
    )

    # Train
    print("\nStarting training...")
    trainer.fit(model, train_loader, val_loader)

    print(f"\nTraining complete!")
    print(f"Best checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_mcc: {checkpoint_callback.best_model_score:.4f}")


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
        '--weight_sup',
        type=float,
        default=None,
        help='Weight supervision loss coefficient (0 = unsupervised)'
    )

    args = argparser.parse_args()
    main(args)
