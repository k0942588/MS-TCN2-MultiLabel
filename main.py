#!/usr/bin/env python3

import torch
from model import Trainer
from batch_gen import BatchGenerator, FeatureLoader
import os
import argparse
import random
import re
import math
import json
import hashlib

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = int(os.environ.get("SEED", "1538574472"))
print(f"Random Seed: {seed}")
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True

parser = argparse.ArgumentParser()
parser.add_argument('--action', default='train')
parser.add_argument('--dataset', default="gtea")
parser.add_argument('--split', default='1')

# features_dim is the original I3D channel count, not the concatenated count.
parser.add_argument('--features_dim', default=None, type=int)
parser.add_argument('--feature_mode', type=lambda x: 'spatial' if x == 'tracking' else x, choices=['i3d','spatial','concat','separate'], default=None, help='tracking (legacy spatial), i3d, concat, separate')
parser.add_argument('--feature_source', choices=['v1','v2a'], default=None, help='Auxiliary representation; inferred for tagged checkpoints')
parser.add_argument('--motion_root', default=None, help='V2-A extraction output directory containing metadata.json and hard/')
parser.add_argument('--tracking_root', default=None, help='Selected tracking source root (V1 or V2-A)')
parser.add_argument('--spatial_root', default=None, help='Legacy V1 root')
parser.add_argument('--tracking_assignment', '--spatial_assignment', dest='spatial_assignment', choices=['hard','soft'], default=None)
parser.add_argument('--tracking_dim', '--spatial_dim', dest='spatial_dim', type=int, default=None)
parser.add_argument('--tracking_scale', '--spatial_scale', dest='spatial_scale', type=float, default=None, help='Concat mode only: 1=plain concat')
parser.add_argument('--tracking_hidden_dim', '--spatial_hidden_dim', dest='spatial_hidden_dim', type=int, default=None, help='Separate mode: channels allocated to spatial branch')
parser.add_argument('--bz', default='1', type=int)
parser.add_argument('--lr', default='0.0005', type=float)

parser.add_argument('--num_f_maps', default=None, type=int)
parser.add_argument('--backbone', choices=['tcn','mlp'], default=None)
parser.add_argument('--mlp_layers', type=int, default=None, help='Number of hidden layers including input projection')

# Need input
parser.add_argument('--num_epochs', type=int)
parser.add_argument('--num_layers_PG', default='11', type=int)
parser.add_argument('--num_layers_R', default='10', type=int)
parser.add_argument('--num_R', default='3', type=int)

# david
parser.add_argument('--bce_pos_weight', type=float, default=1, help='')
parser.add_argument('--smoothing_weight', type=float, default=0.15)
parser.add_argument('--smoothing_tau', type=float, default=4.0)
parser.add_argument(
    '--lambda_count',
    type=float,
    default=0.0,
    help='Weight of masked pairwise conditional count loss. '
         'Set to 0 to disable.'
)
parser.add_argument(
    '--count_balance_beta', type=float, default=0.0,
    help='Type-preserving conditional count balancing: 0=original CE, '
         '0.5=partial, 1=full. Fixed weights calibrated on CAROM split 1 train_aug, B=1.'
)
parser.add_argument('--route_pos_weight', type=float, default=1.0,
                    help='Positive weight for route BCE only; 1=original group CE route term')
parser.add_argument('--refinement_input', choices=['sigmoid', 'logits', 'group_softmax', 'group_softmax_implicit'], default='sigmoid')
parser.add_argument('--save_best_only', action='store_true')
parser.add_argument('--save_every', type=int, default=1)
parser.add_argument('--save_optimizer', action='store_true')
parser.add_argument('--use_best_model', action='store_true')
parser.add_argument('--predict_model_path', type=str, default=None)

# CAROM 32-class (all) or 24-class (vehicle: indices 0..23).
parser.add_argument('--label_set', choices=['all', 'vehicle'], default='all')

# Choose splits and output folders from train.sh / predict.sh.
parser.add_argument('--split_dir', type=str, default=None)
parser.add_argument('--train_set', type=str, default='train')
parser.add_argument('--val_set', type=str, default='val')
parser.add_argument('--test_set', type=str, default='test')
parser.add_argument('--predict_set', type=str, default='val')
parser.add_argument('--model_dir', type=str, default=None)
parser.add_argument('--results_dir', type=str, default=None)

parser.add_argument(
    '--stage_diagnostics',
    action='store_true',
    help='Output stage-wise PG/R mAP and per-class AP for diagnosis.'
)
#

args = parser.parse_args()

# Checkpoints may have a different refinement architecture than main.py defaults.
# Example: best_R1_logits_pw1_s0.15_tau4_lr0.0003_bz1.model
if args.action == 'predict' and args.predict_model_path:
    checkpoint_name = os.path.basename(args.predict_model_path)
    match = re.search(r'(?:^|_)R(\d+)_(group_softmax_implicit|group_softmax36|group_softmax|sigmoid|logits|PGonly)(?:_|\.|$)', checkpoint_name)
    if match:
        args.num_R = int(match.group(1))
        # The prior 24-channel release used the unsuffixed group_softmax tag.
        # New explicit checkpoints have the unambiguous group_softmax36 tag.
        args.refinement_input = {
            'PGonly': 'sigmoid',
            'group_softmax36': 'group_softmax',
            'group_softmax': 'group_softmax_implicit',
        }.get(match.group(2), match.group(2))
        print(f"Checkpoint architecture: num_R={args.num_R}, "
              f"refinement_input={args.refinement_input}")
    else:
        print('WARNING: Cannot infer architecture from checkpoint filename; '
              'using --num_R and --refinement_input')

# MLP architecture is encoded in its checkpoint filename; legacy tags remain TCN.
if args.action == 'predict' and args.predict_model_path:
    name = os.path.basename(args.predict_model_path)
    tag = re.search(r'_mlp-l([1-9]\d*)-h([1-9]\d*)(?=_|\.model$|$)', name)
    if '_mlp-' in name and not tag:
        parser.error('Malformed MLP checkpoint tag')
    if tag:
        inferred = dict(backbone='mlp', mlp_layers=int(tag[1]), num_f_maps=int(tag[2]))
        for key, value in inferred.items():
            if getattr(args, key) not in (None, value):
                parser.error(f'{key} conflicts with MLP checkpoint tag')
            setattr(args, key, value)
    elif args.backbone == 'mlp' and re.search(r'(?:^|_)R\d+_', name):
        parser.error('Legacy tagged TCN checkpoint cannot be loaded as MLP')
args.backbone = args.backbone or 'tcn'
args.mlp_layers = 2 if args.mlp_layers is None else args.mlp_layers
args.num_f_maps = 64 if args.num_f_maps is None else args.num_f_maps
if args.mlp_layers < 1 or args.num_f_maps < 1:
    parser.error('MLP layers and hidden width must be positive')
if args.backbone == 'mlp' and args.num_R != 0:
    parser.error('Frame-wise MLP requires --num_R 0')

# New tagged spatial checkpoints infer the input configuration. Explicit conflicting
# flags fail before the model or feature arrays are loaded.
if args.action == 'predict' and args.predict_model_path:
    checkpoint_name = os.path.basename(args.predict_model_path)
    if re.search(r'(?:^|_)pgf', checkpoint_name):
        raise ValueError('Legacy multi-level PG checkpoint: use the archived original code.')
    tag = re.search(r'(?:^|_)sf(hard|soft)-(spatial|concat|separate)-i(\d+)-d(\d+)-a([0-9.eE+\-]+?)(?:-h(\d+))?(?=_|\.model$|$)', checkpoint_name)
    if tag:
        assignment, mode, i3d, spatial, scale, hidden = tag.groups()
        if (mode == 'separate') != (hidden is not None):
            raise ValueError('Malformed separate-projection checkpoint tag')
        inferred = dict(spatial_assignment=assignment, feature_mode=mode,
                        features_dim=int(i3d), spatial_dim=int(spatial), spatial_scale=float(scale))
        if hidden is not None:
            inferred['spatial_hidden_dim'] = int(hidden)
        for key, value in inferred.items():
            supplied = getattr(args, key)
            if supplied is not None and supplied != value:
                raise ValueError(f'--{key}={supplied} conflicts with checkpoint tag ({value})')
            setattr(args, key, value)
    elif '_sf' in checkpoint_name:
        raise ValueError('Malformed spatial checkpoint tag')
    elif args.feature_mode not in (None, 'i3d'):
        print('WARNING: untagged checkpoint; using explicitly supplied spatial configuration.')

# The V2-A checkpoint tag identifies the extraction configuration, not just D.
# Do not infer direction assignment from spatial_assignment (the grid is hard).
args.feature_mode = args.feature_mode or 'i3d'
expected_motion_id = None
if args.action == 'predict' and args.predict_model_path:
    checkpoint_name = os.path.basename(args.predict_model_path)
    motion_tag = re.search(r'_v2a-([0-9a-f]{16})(?=_|\.model$|$)', checkpoint_name)
    if '_v2a-' in checkpoint_name and not motion_tag:
        parser.error('Malformed V2-A checkpoint tag')
    inferred_source = 'v2a' if motion_tag else 'v1'
    if args.feature_source is not None and args.feature_source != inferred_source:
        parser.error('feature_source conflicts with checkpoint tag')
    args.feature_source = inferred_source
    expected_motion_id = motion_tag.group(1) if motion_tag else None
args.feature_source = args.feature_source or 'v1'
if args.tracking_root is not None:
    if args.feature_mode == 'i3d':
        parser.error('--tracking_root is not used in I3D-only mode')
    key = 'motion_root' if args.feature_source == 'v2a' else 'spatial_root'
    old = getattr(args, key)
    if old is not None and os.path.abspath(old) != os.path.abspath(args.tracking_root):
        parser.error(f'--tracking_root conflicts with --{key}')
    setattr(args, key, args.tracking_root)
args.motion_id = None
args.motion_metadata = None
if args.feature_source == 'v2a':
    if args.dataset != 'carom' or args.feature_mode == 'i3d':
        parser.error('V2-A requires CAROM and spatial/concat/separate feature mode')
    if args.spatial_root is not None:
        parser.error('For V2-A use --motion_root, not --spatial_root')
    args.motion_root = args.motion_root or os.path.join('./data', 'carom', 'motion_features_carom',
        'g16_b4_dt0.5_s0.5_fps30_soft')
    with open(os.path.join(args.motion_root, 'metadata.json'), encoding='utf-8-sig') as f:
        m = json.load(f)
    if (m.get('feature') != 'CAROM_V2A_motion_grid' or m.get('version') != 1
            or m.get('shape') != '[D,T]' or m.get('dtype') != 'float32'
            or m.get('spatial_assignment') != 'hard'
            or m.get('direction_assignment') not in ('hard', 'soft')
            or m.get('flatten_order') != '((y*G+x)*(B+2)+channel)'
            or m.get('direction_order') != 'clockwise from up, then Static, Unknown'):
        parser.error('Unsupported V2-A metadata format')
    g, b = m['grid_size'], m['direction_bins']
    if type(g) is not int or type(b) is not int or g <= 0 or b <= 0 or b % 4:
        parser.error('Invalid V2-A grid size or direction bins')
    d = g*g*(b+2)
    if m['dimension'] != d or (args.spatial_dim is not None and args.spatial_dim != d):
        parser.error('V2-A dimension conflicts with metadata or checkpoint')
    if args.spatial_assignment not in (None, 'hard'):
        parser.error('V2-A spatial assignment is hard (direction assignment is independent)')
    args.spatial_dim, args.spatial_assignment = d, 'hard'
    # Fingerprint representation parameters, excluding paths/splits/file counts.
    # A separately extracted test split with the same parameters is allowed.
    keys = ('feature','version','grid_size','direction_bins','dimension','shape','dtype',
            'flatten_order','direction_order','direction_assignment','spatial_assignment',
            'fps','delta_frames','delta_seconds_actual','static_threshold_mps',
            'static_speed_definition','direction_coordinates','matching','observed_only',
            'edge_tolerance_px','outside_policy','augmentation')
    config = {k: m[k] for k in keys}
    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)
    args.motion_id = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    if expected_motion_id is not None and expected_motion_id != args.motion_id:
        parser.error(f'V2-A metadata mismatch: checkpoint={expected_motion_id}, feature={args.motion_id}. Check --motion_root.')
    args.motion_metadata = canonical
    print(f'V2-A configuration: {canonical}; id={args.motion_id}')
elif args.motion_root is not None:
    parser.error('--motion_root requires V2-A feature source')
args.features_dim = 2048 if args.features_dim is None else args.features_dim
args.spatial_dim = 256 if args.spatial_dim is None else args.spatial_dim
args.spatial_assignment = args.spatial_assignment or 'hard'
args.spatial_scale = 1.0 if args.spatial_scale is None else args.spatial_scale
args.spatial_hidden_dim = 16 if args.spatial_hidden_dim is None else args.spatial_hidden_dim
if args.features_dim <= 0 or args.spatial_dim <= 0:
    parser.error('Feature dimensions must be positive')
if not math.isfinite(args.spatial_scale) or args.spatial_scale <= 0:
    parser.error('spatial_scale must be finite and > 0')
if args.feature_mode != 'concat' and args.spatial_scale != 1.0:
    parser.error('spatial_scale != 1 is supported only in concat mode')
if args.feature_mode == 'separate' and not 0 < args.spatial_hidden_dim < args.num_f_maps:
    parser.error('spatial_hidden_dim must be in 1..num_f_maps-1')

num_epochs = args.num_epochs
features_dim = (args.features_dim if args.feature_mode == "i3d" else args.spatial_dim
                if args.feature_mode == "spatial" else args.features_dim + args.spatial_dim)
bz = args.bz
lr = args.lr

num_layers_PG = args.num_layers_PG
num_layers_R = args.num_layers_R
num_R = args.num_R
num_f_maps = args.num_f_maps

# use the full temporal resolution @ 15fps
sample_rate = 1
# sample input features @ 15fps instead of 30 fps
# for 50salads, and up-sample the output to 30 fps
if args.dataset == "50salads":
    sample_rate = 2
elif args.dataset == "carom":
    sample_rate = 1

split_dir = args.split_dir or "./data/"+args.dataset+"/splits"
vid_list_file = os.path.join(split_dir, args.train_set+".split"+args.split+".bundle")
vid_list_file_tst = os.path.join(split_dir, args.test_set+".split"+args.split+".bundle")
# david
vid_list_file_val = os.path.join(split_dir, args.val_set+".split"+args.split+".bundle")
vid_list_file_predict = os.path.join(split_dir, args.predict_set+".split"+args.split+".bundle")
#
features_path = "./data/"+args.dataset+"/features/"
gt_path = "./data/"+args.dataset+"/groundTruth/"
args.spatial_features_path = None
if args.feature_mode != 'i3d':
    spatial_root = (args.motion_root if args.feature_source == 'v2a' else
                    args.spatial_root or os.path.join('./data', args.dataset, 'spatial_features_carom'))
    args.spatial_features_path = os.path.join(spatial_root, args.spatial_assignment)
feature_loader = FeatureLoader(features_path, args.features_dim, args.feature_mode,
                               args.spatial_features_path, args.spatial_dim)
print(f'Feature source={args.feature_source}, mode={args.feature_mode}, input dim={feature_loader.input_dim}, '
      f'tracking path={args.spatial_features_path}, scale={args.spatial_scale}, backbone={args.backbone}')
# Preflight every exact clip name and full-length feature header before training/prediction.
# No feature data are concatenated or copied in this check.
for bundle in ([vid_list_file, vid_list_file_val] if args.action == 'train' else [vid_list_file_predict]):
    with open(bundle, 'r') as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f'Empty bundle: {bundle}')
    for name in names:
        feature_loader.load(name, check_only=True)
    print(f'Feature alignment preflight PASS: {bundle} ({len(names)} clips)')

mapping_file = "./data/"+args.dataset+"/mapping.txt"

# Keep the original all-class paths; isolate vehicle-only experiments.
base_model_dir = "./models/"+args.dataset+"/split_"+args.split
base_results_dir = "./results/"+args.dataset+"/split_"+args.split
if args.label_set == 'vehicle':
    base_model_dir = os.path.join(base_model_dir, 'vehicle')
    base_results_dir = os.path.join(base_results_dir, 'vehicle')
model_dir = args.model_dir or base_model_dir
results_dir = args.results_dir or base_results_dir

if not os.path.exists(model_dir):
    os.makedirs(model_dir)
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

with open(mapping_file, 'r') as f:
    actions = [
        line.strip() for line in f if line.strip()
    ]

actions_dict = dict()
for a in actions:
    actions_dict[a.split()[1]] = int(a.split()[0])

# Vehicle classes in the existing mapping.txt are indices 0-23.
# GT files remain 32 columns; batch_gen.py and model.py select the first C.
if args.label_set == 'vehicle':
    if args.dataset != 'carom':
        raise ValueError('--label_set vehicle is only defined for dataset carom')
    vehicle_ids = set(range(24))
    mapping_ids = set(actions_dict.values())
    if not vehicle_ids.issubset(mapping_ids):
        raise ValueError('mapping.txt is missing CAROM vehicle indices 0..23')
    actions_dict = {
        action: idx for action, idx in actions_dict.items()
        if idx in vehicle_ids
    }

num_classes = len(actions_dict)
print(f"Label set: {args.label_set}, num_classes: {num_classes}")

# Masked pairwise conditional count loss
count_pairs = None

if args.refinement_input in ('group_softmax', 'group_softmax_implicit'):
    if args.dataset != 'carom' or args.label_set != 'vehicle':
        raise ValueError('group_softmax currently requires CAROM vehicle-only labels')
    if args.lambda_count != 0.0 or args.bce_pos_weight != 1.0:
        raise ValueError('group_softmax requires lambda_count=0 and bce_pos_weight=1')

# Route weighting is independent of count balancing and only valid in group modes.
if not 0.0 < args.route_pos_weight < float('inf'):
    raise ValueError('route_pos_weight must be finite and > 0')
if args.route_pos_weight != 1.0 and args.refinement_input not in ('group_softmax', 'group_softmax_implicit'):
    raise ValueError('route_pos_weight != 1 requires group_softmax')

# These coefficients are fixed from the existing training-only analysis.
# Guard against silently reusing them on a different training configuration.
if not 0.0 <= args.count_balance_beta <= 1.0:
    raise ValueError('count_balance_beta must be in [0, 1]')
if args.count_balance_beta > 0:
    if args.refinement_input not in ('group_softmax', 'group_softmax_implicit'):
        raise ValueError('count balancing requires group_softmax')
    if args.action == 'train' and (
        args.dataset != 'carom' or args.split != '1'
        or args.train_set != 'train_aug' or bz != 1 or sample_rate != 1
    ):
        raise ValueError(
            'Fixed count weights require CAROM split 1 train_aug, bz=1, SR=1. '
            'Recompute the weights before changing this training configuration.'
        )
    if args.action == 'train':
        print('Count balancing weights assume the same GT and effective lengths '
              'as Count_Distribution_Analysis (GT-only).')

if args.lambda_count > 0 or args.refinement_input in ('group_softmax', 'group_softmax_implicit'):
    if args.dataset != 'carom' or args.label_set != 'vehicle':
        raise ValueError(
            'Count loss / group softmax currently require CAROM vehicle-only labels.'
        )

    routes = [
        '12', '13', '14',
        '21', '23', '24',
        '31', '32', '34',
        '41', '42', '43'
    ]

    if num_classes != 24:
        raise ValueError(
            f'Count loss expects 24 classes, got {num_classes}'
        )

    single_indices = []
    multi_indices = []

    for route in routes:
        single_label = route + 'v'
        multi_label = route + 'v+'

        if single_label not in actions_dict:
            raise ValueError(f'Missing label: {single_label}')

        if multi_label not in actions_dict:
            raise ValueError(f'Missing label: {multi_label}')

        single_idx = actions_dict[single_label]
        multi_idx = actions_dict[multi_label]

        single_indices.append(single_idx)
        multi_indices.append(multi_idx)

        print(
            f'Count pair: '
            f'{single_label} ({single_idx}) <-> '
            f'{multi_label} ({multi_idx})'
        )

    all_indices = single_indices + multi_indices

    if sorted(all_indices) != list(range(num_classes)):
        raise ValueError(
            'Invalid count pairs: indices must cover all 24 '
            'vehicle classes exactly once.'
        )

    count_pairs = (single_indices, multi_indices)
    
trainer = Trainer(
    args,
    num_layers_PG,
    num_layers_R,
    num_R,
    num_f_maps,
    features_dim,
    num_classes,
    args.dataset,
    args.split,
    device=device,
    lambda_count=args.lambda_count,
    count_balance_beta=args.count_balance_beta,
    route_pos_weight=args.route_pos_weight,
    count_pairs=count_pairs,
)
if args.action == "train":
    batch_gen = BatchGenerator(num_classes, actions_dict, gt_path, features_path, sample_rate, feature_loader=feature_loader)
    batch_gen.read_data(vid_list_file)
    print(f"Train videos: {len(batch_gen.list_of_examples)}")

    # david
    # validate
    batch_gen_val = BatchGenerator(num_classes, actions_dict, gt_path, features_path, sample_rate, feature_loader=feature_loader)
    batch_gen_val.read_data(vid_list_file_val)
    print(f"Val videos: {len(batch_gen_val.list_of_examples)}")
    #

    trainer.train(model_dir, batch_gen, batch_gen_val, num_epochs=num_epochs, batch_size=bz, learning_rate=lr, device=device)

# if args.action == "predict":
#     #trainer.predict(model_dir, results_dir, features_path, vid_list_file_tst, num_epochs, actions_dict, device, sample_rate)
#     trainer.predict(
#         model_dir, results_dir, features_path, vid_list_file_tst, num_epochs,
#         actions_dict, device, sample_rate, gt_path, mapping_file,
#         use_best_model=args.use_best_model
#     )
if args.action == "predict":
    trainer.predict(
        model_dir, results_dir, features_path, vid_list_file_predict,
        num_epochs, actions_dict, device, sample_rate,
        gt_path, mapping_file,
        use_best_model=args.use_best_model,
        stage_diagnostics=args.stage_diagnostics,
        model_path=args.predict_model_path,
        feature_loader=feature_loader,
    )
