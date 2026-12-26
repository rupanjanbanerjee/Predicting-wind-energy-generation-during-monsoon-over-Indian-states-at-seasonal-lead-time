#!/usr/bin/env python
# coding: utf-8

# # Swin-UNet bias correction of a gridded forecast
#
# The model has three steps:
#   Phase 1 : a global Swin-UNet that maps the forecast field to the raw (observed) field
#   Phase 2 : a small CNN corrector for every region (state), all with the same settings
#   Phase 3 : a constant bias correction for every region
#
# Forward-chaining cross-validation. For every fold:
#   Train      : first year ... (test start - 3)
#   Validation : the 2 years just before the test block
#   Test       : the test block
#
# Output: one .mat file per fold with the calibrated test forecast (lat, lon, time)
#         and one .mat file with all test years together.


# In[ ]:


#### Import libraries

import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.io import savemat
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import binary_dilation

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import Dataset, DataLoader

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Device:", DEVICE)


# In[ ]:


#### Settings (change only this cell)

# Input files (.mat or .nc)
RAW_DATA_FILE = "Use the Raw Data"            # observed / reference data (the target)
FORECAST_DATA_FILE = "Use the Forecast Data"  # forecast data to be corrected

# Names of the variables inside the files
RAW_VARIABLE = "ws10"
FORECAST_VARIABLE = "ws10"
LAT_NAME = "lat"
LON_NAME = "lon"

# Years and months stored in the files
SEASON_MONTHS = [6, 7, 8, 9]       # June, July, August, September (JJAS)
RAW_FIRST_YEAR = 1981
RAW_LAST_YEAR = 2019
FORECAST_FIRST_YEAR = 1981
FORECAST_LAST_YEAR = 2019

# Test blocks (first test year, last test year), one per fold
TEST_BLOCKS = [
    (2007, 2008),
    (2009, 2010),
    (2011, 2012),
    (2013, 2014),
    (2015, 2016),
    (2017, 2018),
    (2019, 2019),
]
FOLDS_TO_RUN = None      # e.g. [1] to run only fold 1; None = all folds
N_VAL_YEARS = 2          # number of validation years before each test block

# Regions (states) for Phase 2
# Set REGION_SHAPEFILE = None to use the whole domain as one region
REGION_SHAPEFILE = None             # e.g. "India_State_Shapefile/India_State_Boundary.shp"
REGION_NAME_COLUMN = "State_Name"   # column in the shapefile with the region names
EXCLUDE_REGIONS = []                # e.g. ["Andaman & Nicobar", "Lakshadweep"]
REGION_PAD_CELLS = 1                # extra grid boxes around every region

# Output
OUT_DIR = Path("swinunet_output")
OUT_PREFIX = "swinunet_calibrated_forecast"
PUT_NAN_BACK = True      # put NaN back in the saved arrays where the input data had NaN

# Run control
QUICK_RUN = False        # True = only a few epochs, to check that the code runs
SEED = 0
PRINT_EVERY = 10

# Phase 1: global Swin-UNet
PATCH_SIZE = 4
WINDOW_SIZE = 3
EMBED_DIM = 96
DEPTHS = [2, 2, 6]
NUM_HEADS = [4, 8, 16]
DROPOUT = 0.1
ATTN_DROPOUT = 0.1
G_BATCH = 8
G_EPOCHS = 300
G_WARMUP = 25
G_PATIENCE = 60
G_LR = 2e-5
G_MIN_LR = 1e-7
G_WEIGHT_DECAY = 0.02
REGION_LOSS_WEIGHT = 4.0  # loss weight inside the regions (1.0 outside)

# Phase 2: region corrector (same settings for all regions)
SC_EMBED_DIM = 48
SC_N_LAYERS = 3
SC_KERNEL_SIZE = 3
SC_DROPOUT = 0.25
SC_BATCH = 16
SC_EPOCHS = 200
SC_WARMUP = 15
SC_PATIENCE = 50
SC_LR = 5e-5
SC_MIN_LR = 1e-6
SC_WEIGHT_DECAY = 0.05

# Phase 3: bias correction
BIAS_MAX_ABS = 0.15      # largest allowed bias correction (data units)

if QUICK_RUN:
    G_EPOCHS = 6
    G_WARMUP = 2
    G_PATIENCE = 6
    SC_EPOCHS = 6
    SC_WARMUP = 2
    SC_PATIENCE = 6
    PRINT_EVERY = 1

OUT_DIR.mkdir(parents=True, exist_ok=True)


# In[ ]:


#### Load forecast and raw data

def make_dates(first_year, last_year):
    """All days of SEASON_MONTHS from first_year to last_year."""
    days = pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq="D")
    days = days[days.month.isin(SEASON_MONTHS)]
    return days


def load_file(path, variable):
    """Read one .mat or .nc file. Returns (data, lat, lon)."""

    if str(path).endswith(".nc"):
        import xarray as xr
        ds = xr.open_dataset(path)
        da = ds[variable].transpose(LAT_NAME, LON_NAME, ...)
        data = np.array(da.values, dtype=np.float32)
        data = data.reshape(data.shape[0], data.shape[1], -1)     # (lat, lon, time)
        lat = np.array(ds[LAT_NAME].values, dtype=float)
        lon = np.array(ds[LON_NAME].values, dtype=float)
        return data, lat, lon

    try:
        import mat73
        d = mat73.loadmat(path)                     # MATLAB v7.3 files
    except Exception:
        d = sio.loadmat(path)                       # older MATLAB files

    data = np.array(d[variable], dtype=np.float32)
    lat = np.array(d[LAT_NAME], dtype=float).ravel()
    lon = np.array(d[LON_NAME], dtype=float).ravel()
    return data, lat, lon


def make_time_lat_lon(data, lat, lon, n_days, name):
    """Reorder the array to (time, lat, lon)."""

    data = np.squeeze(data)

    # find the time axis (the axis whose length is the number of days)
    time_axis = None
    for axis in range(data.ndim):
        if data.shape[axis] == n_days:
            time_axis = axis
    if time_axis is None:
        raise ValueError(f"{name}: no axis of length {n_days} in shape {data.shape}")

    data = np.moveaxis(data, time_axis, 0)

    # if the grid is stored as (lon, lat), swap it to (lat, lon)
    if data.shape[1] == len(lon) and data.shape[2] == len(lat) and len(lat) != len(lon):
        data = np.transpose(data, (0, 2, 1))

    return data


raw_data, lat_raw, lon_raw = load_file(RAW_DATA_FILE, RAW_VARIABLE)
forecast_data, lat_for, lon_for = load_file(FORECAST_DATA_FILE, FORECAST_VARIABLE)

dates_raw = make_dates(RAW_FIRST_YEAR, RAW_LAST_YEAR)
dates_for = make_dates(FORECAST_FIRST_YEAR, FORECAST_LAST_YEAR)

raw_data = make_time_lat_lon(raw_data, lat_raw, lon_raw, len(dates_raw), "Raw data")
forecast_data = make_time_lat_lon(forecast_data, lat_for, lon_for, len(dates_for), "Forecast data")

# Keep only the years that are in both files
FIRST_YEAR = max(RAW_FIRST_YEAR, FORECAST_FIRST_YEAR)
LAST_YEAR = min(RAW_LAST_YEAR, FORECAST_LAST_YEAR)

keep_raw = (dates_raw.year >= FIRST_YEAR) & (dates_raw.year <= LAST_YEAR)
keep_for = (dates_for.year >= FIRST_YEAR) & (dates_for.year <= LAST_YEAR)
raw_data = raw_data[keep_raw]
forecast_data = forecast_data[keep_for]

DATES = make_dates(FIRST_YEAR, LAST_YEAR)
YEARS = DATES.year.values

# If the forecast grid is larger than the raw grid, keep only the raw grid points
if forecast_data.shape != raw_data.shape:
    lat_index = []
    for value in lat_raw:
        lat_index.append(np.argmin(np.abs(lat_for - value)))
    lon_index = []
    for value in lon_raw:
        lon_index.append(np.argmin(np.abs(lon_for - value)))
    forecast_data = forecast_data[:, lat_index, :]
    forecast_data = forecast_data[:, :, lon_index]
    print("Forecast cut to the raw-data grid:", forecast_data.shape)

if forecast_data.shape != raw_data.shape:
    raise ValueError("Forecast and raw data are on different grids. Regrid them to a common grid first.")

LAT = lat_raw
LON = lon_raw

print("Data shape (time, lat, lon):", raw_data.shape)
print("Period:", FIRST_YEAR, "-", LAST_YEAR)


# In[ ]:


#### Apply padding to outermost boundary (fill NaN with the nearest valid value)

def fill_nearest(a):
    a = a.copy()
    mask = np.isnan(a)
    if not mask.any():
        return a
    # indices of the nearest non-NaN neighbour for each NaN cell
    idx = distance_transform_edt(mask, return_distances=False, return_indices=True)
    return a[tuple(idx)]


# grid cells that had NaN in either file (used to put NaN back in the output)
NAN_MASK = np.isnan(raw_data).any(axis=0) | np.isnan(forecast_data).any(axis=0)

OBS_ALL = fill_nearest(raw_data).astype(np.float32)        # (time, lat, lon)
FC_ALL = fill_nearest(forecast_data).astype(np.float32)    # (time, lat, lon)

NLAT = OBS_ALL.shape[1]
NLON = OBS_ALL.shape[2]

# The Swin-UNet needs a grid size that is a multiple of PATCH_SIZE * WINDOW_SIZE
multiple = PATCH_SIZE * WINDOW_SIZE
PAD_NLAT = math.ceil(NLAT / multiple) * multiple
PAD_NLON = math.ceil(NLON / multiple) * multiple

print("Grid:", (NLAT, NLON), "-> padded for Swin-UNet:", (PAD_NLAT, PAD_NLON))
print("Cells filled from the nearest neighbour:", int(NAN_MASK.sum()))


# In[ ]:


#### Region masks (one mask per state, with REGION_PAD_CELLS boxes of margin)

REGION_MASKS = {}

if REGION_SHAPEFILE is None:
    REGION_MASKS["Domain"] = np.ones((NLAT, NLON), dtype=bool)

else:
    import geopandas as gpd
    from shapely.geometry import Point

    shp = gpd.read_file(REGION_SHAPEFILE)
    if shp.crs is not None and not shp.crs.is_geographic:
        shp = shp.to_crs(epsg=4326)

    for _, row in shp.iterrows():
        name = str(row[REGION_NAME_COLUMN]).strip()
        if name in EXCLUDE_REGIONS:
            continue
        if row.geometry is None or row.geometry.is_empty:
            continue

        # grid points inside the region
        core = np.zeros((NLAT, NLON), dtype=bool)
        for i in range(NLAT):
            for j in range(NLON):
                if row.geometry.contains(Point(LON[j], LAT[i])):
                    core[i, j] = True

        # region smaller than one grid box: use the nearest grid point
        if core.sum() == 0:
            centre = row.geometry.representative_point()
            inside = (LON.min() <= centre.x <= LON.max()) and (LAT.min() <= centre.y <= LAT.max())
            if not inside:
                continue
            core[np.argmin(np.abs(LAT - centre.y)), np.argmin(np.abs(LON - centre.x))] = True

        # add the margin
        if REGION_PAD_CELLS > 0:
            size = 2 * REGION_PAD_CELLS + 1
            core = binary_dilation(core, structure=np.ones((size, size), dtype=bool))

        # a region split into several polygons: join them
        if name in REGION_MASKS:
            REGION_MASKS[name] = REGION_MASKS[name] | core
        else:
            REGION_MASKS[name] = core

REGIONS = sorted(REGION_MASKS.keys())

print("Number of regions:", len(REGIONS))
for name in REGIONS:
    print(f"  {name}: {int(REGION_MASKS[name].sum())} grid points")

# Loss weight map: REGION_LOSS_WEIGHT inside any region, 1.0 outside
in_any_region = np.zeros((NLAT, NLON), dtype=bool)
for name in REGIONS:
    in_any_region = in_any_region | REGION_MASKS[name]

weight_map = np.where(in_any_region, REGION_LOSS_WEIGHT, 1.0).astype(np.float32)
WEIGHT_MAP = torch.from_numpy(weight_map[None, None]).to(DEVICE)    # (1, 1, lat, lon)


# In[ ]:


#### Helper functions

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Normalisation: (x - mean) / (3 * std), clipped to [-1, 1]
def make_stats(fc, obs):
    stats = {
        "fc_mean": float(fc.mean()),
        "fc_std": float(fc.std()) + 1e-8,
        "obs_mean": float(obs.mean()),
        "obs_std": float(obs.std()) + 1e-8,
    }
    return stats


def normalise_fc(x, stats):
    x = (x - stats["fc_mean"]) / (3.0 * stats["fc_std"])
    return np.clip(x, -1, 1).astype(np.float32)


def normalise_obs(x, stats):
    x = (x - stats["obs_mean"]) / (3.0 * stats["obs_std"])
    return np.clip(x, -1, 1).astype(np.float32)


def denormalise_obs(x, stats):
    return x * 3.0 * stats["obs_std"] + stats["obs_mean"]


def rmse(pred, obs):
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def climatology_for_dates(obs_train, dates_train, dates_target):
    """For every target day: mean of the training years on the same calendar day."""
    day_train = np.array(dates_train.strftime("%m-%d"))
    day_target = np.array(dates_target.strftime("%m-%d"))
    clim = np.zeros((len(dates_target), NLAT, NLON), dtype=np.float32)
    for t in range(len(dates_target)):
        same_day = day_train == day_target[t]
        if same_day.any():
            clim[t] = obs_train[same_day].mean(axis=0)
        else:
            clim[t] = obs_train.mean(axis=0)
    return clim


def region_skill(pred, obs, clim_rmse_map):
    """RMSE skill score per region: mean over the region of 1 - RMSE(pred) / RMSE(climatology)."""
    pred_rmse_map = np.sqrt(np.mean((pred - obs) ** 2, axis=0))
    skill_map = 1.0 - pred_rmse_map / (clim_rmse_map + 1e-8)
    skill = {}
    for name in REGIONS:
        skill[name] = float(skill_map[REGION_MASKS[name]].mean())
    mean_skill = float(np.mean(list(skill.values())))
    return skill, mean_skill


def file_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def make_scheduler(optimizer, warmup, epochs, min_lr):
    """Linear warm-up, then cosine decay."""
    warm = LinearLR(optimizer, start_factor=1e-4, end_factor=1.0, total_iters=warmup)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup), eta_min=min_lr)
    return SequentialLR(optimizer, [warm, cosine], milestones=[warmup])


# In[ ]:


#### Phase 1 model: global Swin-UNet

def window_partition(x, ws):
    """(B, H, W, C) -> (number of windows * B, ws, ws, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(-1, ws, ws, C)


def window_reverse(windows, ws, H, W):
    """(number of windows * B, ws, ws, C) -> (B, H, W, C)"""
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Self-attention inside one window, with a relative position bias."""

    def __init__(self, dim, ws, n_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.ws = ws
        self.n_heads = n_heads
        self.scale = (dim // n_heads) ** -0.5

        self.rel_bias = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, n_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij"))
        coords = coords.flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("rel_index", rel.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)

        bias = self.rel_bias[self.rel_index.view(-1)].view(self.ws ** 2, self.ws ** 2, -1)
        attn = attn + bias.permute(2, 0, 1).unsqueeze(0)

        if mask is not None:
            n_windows = mask.shape[0]
            attn = attn.view(B_ // n_windows, n_windows, self.n_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.n_heads, N, N)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class SwinBlock(nn.Module):
    """Window attention + MLP, with an optional shifted window."""

    def __init__(self, dim, H, W, n_heads, ws, shift, drop, attn_drop):
        super().__init__()
        self.H = H
        self.W = W
        self.ws = ws
        if ws >= min(H, W):
            self.shift = 0
        else:
            self.shift = shift

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, n_heads, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(4 * dim, dim),
            nn.Dropout(drop),
        )

        # attention mask for the shifted windows
        if self.shift > 0:
            s = self.shift
            img_mask = torch.zeros(1, H, W, 1)
            count = 0
            for h in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                for w in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                    img_mask[:, h, w, :] = count
                    count += 1
            mask_windows = window_partition(img_mask, ws).view(-1, ws * ws)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0)
            attn_mask = attn_mask.masked_fill(attn_mask == 0, 0.0)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.H, self.W
        B, L, C = x.shape
        shortcut = x

        x = self.norm1(x).view(B, H, W, C)
        if self.shift > 0:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))

        windows = window_partition(x, self.ws).view(-1, self.ws * self.ws, C)
        windows = self.attn(windows, self.attn_mask)
        windows = windows.view(-1, self.ws, self.ws, C)
        x = window_reverse(windows, self.ws, H, W)

        if self.shift > 0:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))

        x = shortcut + x.view(B, L, C)
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging(nn.Module):
    """Halve the grid size, double the number of channels."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduce = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        if H % 2 == 1:
            x = F.pad(x, (0, 0, 0, 0, 0, 1))
        if W % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1, 0, 0))
        x0 = x[:, 0::2, 0::2]
        x1 = x[:, 1::2, 0::2]
        x2 = x[:, 0::2, 1::2]
        x3 = x[:, 1::2, 1::2]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        new_H, new_W = x.shape[1], x.shape[2]
        x = x.view(B, -1, 4 * C)
        x = self.reduce(self.norm(x))
        return x, new_H, new_W


class SwinStage(nn.Module):
    """Several Swin blocks; every second block uses shifted windows."""

    def __init__(self, dim, H, W, depth, n_heads, ws, drop, attn_drop):
        super().__init__()
        # the window must divide the grid: use the largest size <= ws that does
        while H % ws != 0 or W % ws != 0:
            ws = ws - 1

        blocks = []
        for i in range(depth):
            if i % 2 == 1 and ws < min(H, W):
                shift = ws // 2
            else:
                shift = 0
            blocks.append(SwinBlock(dim, H, W, n_heads, ws, shift, drop, attn_drop))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class DecoderBlock(nn.Module):
    """Upsample, join with the skip connection, two convolutions."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class GlobalSwinUnet(nn.Module):
    """Output = forecast + sigmoid(alpha) * correction (all in normalised units)."""

    def __init__(self):
        super().__init__()
        n_stages = len(DEPTHS)

        self.patch_embed = nn.Conv2d(1, EMBED_DIM, PATCH_SIZE, PATCH_SIZE)
        self.patch_norm = nn.LayerNorm(EMBED_DIM)

        # grid size and number of channels of every stage
        self.sizes = []
        H = PAD_NLAT // PATCH_SIZE
        W = PAD_NLON // PATCH_SIZE
        for i in range(n_stages):
            self.sizes.append((H, W))
            H = math.ceil(H / 2)
            W = math.ceil(W / 2)
        self.dims = [EMBED_DIM * (2 ** i) for i in range(n_stages)]

        # encoder
        self.stages = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.merges = nn.ModuleList()
        for i in range(n_stages):
            H, W = self.sizes[i]
            self.stages.append(SwinStage(self.dims[i], H, W, DEPTHS[i], NUM_HEADS[i], WINDOW_SIZE, DROPOUT, ATTN_DROPOUT))
            self.norms.append(nn.LayerNorm(self.dims[i]))
            if i < n_stages - 1:
                self.merges.append(PatchMerging(self.dims[i]))

        # decoder (from the deepest stage back to the first)
        self.decoders = nn.ModuleList()
        for i in range(n_stages - 2, -1, -1):
            self.decoders.append(DecoderBlock(self.dims[i + 1], self.dims[i], self.dims[i]))

        # back to the full grid (x4) and one output channel
        self.up1 = nn.ConvTranspose2d(self.dims[0], self.dims[0] // 2, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(self.dims[0] // 2, self.dims[0] // 4, 2, stride=2)
        self.head = nn.Sequential(
            nn.Conv2d(self.dims[0] // 4, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Tanh(),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def tokens_to_map(self, tokens, dim, H, W):
        return tokens.transpose(1, 2).reshape(-1, dim, H, W)

    def forward(self, x):
        n_stages = len(self.stages)

        # pad the grid (right and bottom) to the Swin size
        x_pad = F.pad(x, (0, PAD_NLON - NLON, 0, PAD_NLAT - NLAT))

        # patch embedding -> tokens (B, H*W, C)
        tokens = self.patch_embed(x_pad).flatten(2).transpose(1, 2)
        tokens = self.patch_norm(tokens)

        # encoder
        skips = []
        H, W = self.sizes[0]
        for i in range(n_stages):
            tokens = self.stages[i](tokens)
            tokens = self.norms[i](tokens)
            if i < n_stages - 1:
                skips.append((tokens, H, W))
                tokens, H, W = self.merges[i](tokens, H, W)

        # decoder
        feature = self.tokens_to_map(tokens, self.dims[-1], H, W)
        for i, decoder in enumerate(self.decoders):
            skip_tokens, sH, sW = skips[-1 - i]
            skip = self.tokens_to_map(skip_tokens, self.dims[n_stages - 2 - i], sH, sW)
            feature = decoder(feature, skip)

        # correction on the original grid
        correction = self.head(self.up2(self.up1(feature)))
        correction = correction[:, :, :NLAT, :NLON]
        return x + torch.sigmoid(self.alpha) * correction


class WeightedLoss(nn.Module):
    """0.6 x weighted MSE + 0.4 x weighted Huber."""

    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, pred, target):
        mse = ((pred - target) ** 2 * self.weight).mean()
        huber = (F.huber_loss(pred, target, delta=1.0, reduction="none") * self.weight).mean()
        return 0.6 * mse + 0.4 * huber


n_params = sum(p.numel() for p in GlobalSwinUnet().parameters())
print(f"GlobalSwinUnet parameters: {n_params:,}")


# In[ ]:


#### Phase 2 model: region corrector (same settings for every region)

class RegionCorrector(nn.Module):
    """
    Input  : forecast, global prediction, forecast - global prediction  (normalised)
    Output : global prediction + sigmoid(blend) * correction
    blend starts at -4, so the correction starts close to zero.
    """

    def __init__(self):
        super().__init__()
        pad = SC_KERNEL_SIZE // 2

        layers = [
            nn.Conv2d(3, SC_EMBED_DIM, SC_KERNEL_SIZE, padding=pad),
            nn.BatchNorm2d(SC_EMBED_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout2d(SC_DROPOUT),
        ]
        for _ in range(SC_N_LAYERS - 2):
            layers += [
                nn.Conv2d(SC_EMBED_DIM, SC_EMBED_DIM, SC_KERNEL_SIZE, padding=pad),
                nn.BatchNorm2d(SC_EMBED_DIM),
                nn.ReLU(inplace=True),
                nn.Dropout2d(SC_DROPOUT),
            ]
        layers += [
            nn.Conv2d(SC_EMBED_DIM, SC_EMBED_DIM // 2, SC_KERNEL_SIZE, padding=pad),
            nn.BatchNorm2d(SC_EMBED_DIM // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(SC_EMBED_DIM // 2, 1, 1),
            nn.Tanh(),
        ]
        self.net = nn.Sequential(*layers)
        self.blend = nn.Parameter(torch.full((1,), -4.0))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, fc, global_pred):
        x = torch.cat([fc, global_pred, fc - global_pred], dim=1)
        correction = self.net(x)
        return global_pred + torch.sigmoid(self.blend) * correction


# In[ ]:


#### Datasets

class GlobalDataset(Dataset):
    """Normalised (forecast, raw) pairs, one day per item."""

    def __init__(self, fc, obs, stats):
        self.fc = torch.from_numpy(normalise_fc(fc, stats)[:, None])      # (N, 1, lat, lon)
        self.obs = torch.from_numpy(normalise_obs(obs, stats)[:, None])

    def __len__(self):
        return len(self.fc)

    def __getitem__(self, i):
        return self.fc[i], self.obs[i]


class CorrectorDataset(Dataset):
    """Normalised (forecast, global prediction, raw), one day per item."""

    def __init__(self, fc_norm, global_pred_norm, obs_norm):
        self.fc = torch.from_numpy(fc_norm[:, None])
        self.gp = global_pred_norm
        self.obs = torch.from_numpy(obs_norm[:, None])

    def __len__(self):
        return len(self.fc)

    def __getitem__(self, i):
        return self.fc[i], self.gp[i], self.obs[i]


# In[ ]:


#### Training and prediction functions

def predict_global(model, dataset):
    """Global model prediction (normalised), (N, 1, lat, lon) on the CPU."""
    model.eval()
    out = []
    with torch.no_grad():
        for fc, _ in DataLoader(dataset, batch_size=32, shuffle=False):
            out.append(model(fc.to(DEVICE)).cpu())
    return torch.cat(out)


def train_global(train_ds, val_ds, stats, clim_rmse_val, checkpoint, tag):
    """Phase 1. Keeps the epoch with the best validation skill."""
    model = GlobalSwinUnet().to(DEVICE)
    loss_fn = WeightedLoss(WEIGHT_MAP)
    optimizer = AdamW(model.parameters(), lr=G_LR, weight_decay=G_WEIGHT_DECAY)
    scheduler = make_scheduler(optimizer, G_WARMUP, G_EPOCHS, G_MIN_LR)
    train_loader = DataLoader(train_ds, batch_size=G_BATCH, shuffle=True)

    val_obs = denormalise_obs(val_ds.obs, stats).numpy()[:, 0]

    best_skill = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, G_EPOCHS + 1):

        # train one epoch
        model.train()
        losses = []
        for fc, obs in train_loader:
            fc = fc.to(DEVICE)
            obs = obs.to(DEVICE)
            loss = loss_fn(model(fc), obs)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        # validate
        val_pred = denormalise_obs(predict_global(model, val_ds), stats).numpy()[:, 0]
        _, skill = region_skill(val_pred, val_obs, clim_rmse_val)

        if epoch % PRINT_EVERY == 0 or epoch <= 3:
            print(f"  [{tag}] Phase-1 epoch {epoch}/{G_EPOCHS}  loss={np.mean(losses):.4f}  "
                  f"val RMSE={rmse(val_pred, val_obs):.4f}  val skill={skill:+.4f}")

        # early stopping
        if skill > best_skill:
            best_skill = skill
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= G_PATIENCE:
                print(f"  [{tag}] Phase-1 early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()

    # skill of the best global model in every region (used in Phase 2)
    val_pred = denormalise_obs(predict_global(model, val_ds), stats).numpy()[:, 0]
    region_skills, _ = region_skill(val_pred, val_obs, clim_rmse_val)

    print(f"  [{tag}] Phase-1 best val skill = {best_skill:+.4f} (epoch {best_epoch})")
    return model, region_skills


def train_one_corrector(region, train_ds, val_ds, stats, clim_rmse_val, checkpoint):
    """Phase 2 for one region. Returns the corrector and its best validation skill."""
    mask = REGION_MASKS[region]
    mask_t = torch.from_numpy(mask.astype(np.float32)).to(DEVICE)
    clim_rmse = float(clim_rmse_val[mask].mean())

    corrector = RegionCorrector().to(DEVICE)
    optimizer = AdamW(corrector.parameters(), lr=SC_LR, weight_decay=SC_WEIGHT_DECAY)
    scheduler = make_scheduler(optimizer, SC_WARMUP, SC_EPOCHS, SC_MIN_LR)
    train_loader = DataLoader(train_ds, batch_size=SC_BATCH, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=SC_BATCH, shuffle=False)

    val_obs = denormalise_obs(val_ds.obs, stats).numpy()[:, 0]

    best_skill = -np.inf
    epochs_without_improvement = 0

    for epoch in range(1, SC_EPOCHS + 1):

        # train one epoch (loss only inside the region)
        corrector.train()
        for fc, gp, obs in train_loader:
            fc = fc.to(DEVICE)
            gp = gp.to(DEVICE)
            obs = obs.to(DEVICE)
            pred = corrector(fc, gp)
            mse = ((pred - obs) ** 2 * mask_t).mean()
            huber = (F.huber_loss(pred, obs, delta=1.0, reduction="none") * mask_t).mean()
            loss = 0.6 * mse + 0.4 * huber
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(corrector.parameters(), 0.5)
            optimizer.step()
        scheduler.step()

        # validate (skill inside the region)
        corrector.eval()
        val_pred = []
        with torch.no_grad():
            for fc, gp, _ in val_loader:
                p = corrector(fc.to(DEVICE), gp.to(DEVICE))
                val_pred.append(denormalise_obs(p, stats).cpu().numpy()[:, 0])
        val_pred = np.concatenate(val_pred)
        skill = 1.0 - rmse(val_pred[:, mask], val_obs[:, mask]) / (clim_rmse + 1e-8)

        # early stopping
        if skill > best_skill:
            best_skill = skill
            epochs_without_improvement = 0
            torch.save(corrector.state_dict(), checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= SC_PATIENCE:
                break

    corrector.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    corrector.eval()
    return corrector, best_skill


def apply_correctors(correctors, use_corrector, fc_norm, global_pred_norm, stats):
    """Global prediction, replaced inside every region by its corrector (if it is used).
    Where the margins of two regions overlap, the two corrector outputs are averaged."""
    total = torch.zeros_like(global_pred_norm)
    count = torch.zeros((NLAT, NLON))
    dataset = CorrectorDataset(fc_norm, global_pred_norm, np.zeros_like(fc_norm))

    for region in REGIONS:
        if not use_corrector[region]:
            continue
        mask = torch.from_numpy(REGION_MASKS[region])
        out = []
        with torch.no_grad():
            for fc, gp, _ in DataLoader(dataset, batch_size=32, shuffle=False):
                out.append(correctors[region](fc.to(DEVICE), gp.to(DEVICE)).cpu())
        out = torch.cat(out)
        total[:, :, mask] += out[:, :, mask]
        count[mask] += 1

    result = global_pred_norm.clone()
    covered = count > 0
    result[:, :, covered] = total[:, :, covered] / count[covered]
    return denormalise_obs(result, stats).numpy()[:, 0]


def fit_bias(val_pred, val_obs):
    """Phase 3. One bias per region from the validation years (clipped).
    It is used only if it lowers the validation RMSE of that region."""
    bias_sum = np.zeros((NLAT, NLON), dtype=np.float32)
    bias_count = np.zeros((NLAT, NLON), dtype=np.float32)
    use_bias = {}

    for region in REGIONS:
        mask = REGION_MASKS[region]
        bias = float(np.mean(val_pred[:, mask] - val_obs[:, mask]))
        bias = float(np.clip(bias, -BIAS_MAX_ABS, BIAS_MAX_ABS))

        rmse_before = rmse(val_pred[:, mask], val_obs[:, mask])
        rmse_after = rmse(val_pred[:, mask] - bias, val_obs[:, mask])
        use_bias[region] = bool(rmse_after < rmse_before)

        if use_bias[region]:
            bias_sum[mask] += bias
            bias_count[mask] += 1

    bias_map = np.where(bias_count > 0, bias_sum / np.maximum(bias_count, 1), 0.0).astype(np.float32)
    return bias_map, use_bias


def to_lat_lon_time(a):
    """(time, lat, lon) -> (lat, lon, time) for saving, with NaN put back if PUT_NAN_BACK."""
    a = np.moveaxis(np.array(a, dtype=np.float32), 0, -1).copy()
    if PUT_NAN_BACK:
        a[NAN_MASK] = np.nan
    return a


# In[ ]:


#### Fitting the model fold by fold and saving the calibrated test forecast

all_final, all_ensemble, all_global, all_forecast, all_obs, all_dates = [], [], [], [], [], []

for fold, (test_first, test_last) in enumerate(TEST_BLOCKS, start=1):

    if FOLDS_TO_RUN is not None and fold not in FOLDS_TO_RUN:
        continue

    tag = f"fold{fold}"
    fold_dir = OUT_DIR / tag
    fold_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED + fold)

    # ---- years of this fold ----
    val_first = test_first - N_VAL_YEARS
    val_last = test_first - 1
    train_first = FIRST_YEAR
    train_last = val_first - 1

    is_train = (YEARS >= train_first) & (YEARS <= train_last)
    is_val = (YEARS >= val_first) & (YEARS <= val_last)
    is_test = (YEARS >= test_first) & (YEARS <= test_last)

    print(f"\n===== FOLD {fold}: train {train_first}-{train_last} | val {val_first}-{val_last} | test {test_first}-{test_last} =====")

    fc_train, obs_train = FC_ALL[is_train], OBS_ALL[is_train]
    fc_val, obs_val = FC_ALL[is_val], OBS_ALL[is_val]
    fc_test, obs_test = FC_ALL[is_test], OBS_ALL[is_test]

    # ---- normalisation from the training years only ----
    stats = make_stats(fc_train, obs_train)
    with open(fold_dir / "norm_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    train_ds = GlobalDataset(fc_train, obs_train, stats)
    val_ds = GlobalDataset(fc_val, obs_val, stats)
    test_ds = GlobalDataset(fc_test, obs_test, stats)

    # ---- reference for the validation skill: climatology of the training years ----
    clim_val = climatology_for_dates(obs_train, DATES[is_train], DATES[is_val])
    clim_rmse_val = np.sqrt(np.mean((clim_val - obs_val) ** 2, axis=0))

    # ---- Phase 1: global Swin-UNet ----
    global_model, global_skill = train_global(train_ds, val_ds, stats, clim_rmse_val, fold_dir / "best_global.pth", tag)

    gp_train = predict_global(global_model, train_ds)
    gp_val = predict_global(global_model, val_ds)
    gp_test = predict_global(global_model, test_ds)

    # ---- Phase 2: one corrector per region ----
    fc_train_n = normalise_fc(fc_train, stats)
    fc_val_n = normalise_fc(fc_val, stats)
    fc_test_n = normalise_fc(fc_test, stats)

    corrector_train_ds = CorrectorDataset(fc_train_n, gp_train, normalise_obs(obs_train, stats))
    corrector_val_ds = CorrectorDataset(fc_val_n, gp_val, normalise_obs(obs_val, stats))

    correctors = {}
    use_corrector = {}
    for region in REGIONS:
        checkpoint = fold_dir / f"best_corrector_{file_name(region)}.pth"
        corrector, skill = train_one_corrector(region, corrector_train_ds, corrector_val_ds, stats, clim_rmse_val, checkpoint)
        correctors[region] = corrector
        use_corrector[region] = bool(skill > global_skill[region])
        if use_corrector[region]:
            decision = "use corrector"
        else:
            decision = "keep global"
        print(f"  [{tag}] {region}: corrector skill {skill:+.4f}, global skill {global_skill[region]:+.4f} -> {decision}")

    # ---- Phase 3: bias correction from the validation years ----
    val_ensemble = apply_correctors(correctors, use_corrector, fc_val_n, gp_val, stats)
    bias_map, use_bias = fit_bias(val_ensemble, obs_val)

    # ---- Generating predictions on test data ----
    global_test = denormalise_obs(gp_test, stats).numpy()[:, 0]
    ensemble_test = apply_correctors(correctors, use_corrector, fc_test_n, gp_test, stats)
    final_test = ensemble_test - bias_map

    print(f"  [{tag}] test RMSE: forecast {rmse(fc_test, obs_test):.4f} -> calibrated {rmse(final_test, obs_test):.4f}")

    # ---- Export to .mat file ----
    test_dates = DATES[is_test].strftime("%Y%m%d").astype(int).values

    result = {
        "swin_cal": to_lat_lon_time(final_test),         # final calibrated forecast (lat, lon, time)
        "forecast": to_lat_lon_time(fc_test),            # input forecast
        "raw": to_lat_lon_time(obs_test),                # raw (observed) data
        "bias_map": bias_map,
        "lat": LAT,
        "lon": LON,
        "dates": test_dates,
        "train_years": [train_first, train_last],
        "val_years": [val_first, val_last],
        "test_years": [test_first, test_last],
        "corrector_used": json.dumps(use_corrector),
        "bias_used": json.dumps(use_bias),
    }
    out_file = OUT_DIR / f"{OUT_PREFIX}_{test_first}_{test_last}.mat"
    savemat(out_file, result)
    print(f"  [{tag}] saved {out_file}")

    all_final.append(final_test)
    all_forecast.append(fc_test)
    all_obs.append(obs_test)
    all_dates.append(test_dates)


# In[ ]:


#### Export all test years together to one .mat file

if len(all_final) > 0:
    dates_all = np.concatenate(all_dates)
    first_year = dates_all[0] // 10000
    last_year = dates_all[-1] // 10000

    result = {
        "swin_cal": to_lat_lon_time(np.concatenate(all_final)),
        "forecast": to_lat_lon_time(np.concatenate(all_forecast)),
        "raw": to_lat_lon_time(np.concatenate(all_obs)),
        "lat": LAT,
        "lon": LON,
        "dates": dates_all,
    }
    out_file = OUT_DIR / f"{OUT_PREFIX}_{first_year}_{last_year}_all_folds.mat"
    savemat(out_file, result)
    print("saved", out_file)
