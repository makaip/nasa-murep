import os
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter
import warnings
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import NICE_STEPS, nice_limits
from matplotlib.ticker import FixedLocator, MaxNLocator

plt.style.use('default')
target_year = 2018
# YUC_FIGS_ROOT redirects output (default yucatan/figs); YUC_DEPTH10=1 drops < 10 m pixels (depth10-everywhere)
FIGS_DIR = Path(os.environ.get('YUC_FIGS_ROOT', Path(__file__).resolve().parents[3] / 'figs')) / 'histograms'
DEPTH10 = os.environ.get('YUC_DEPTH10') == '1'

try:
    with open(r'E:\satdata\Custom\yucatan_sst_chlor_cdomslope_ssl_bathy_2010-2019_v4.pkl', 'rb') as f:
        data = pickle.load(f)

    df = data['data']
    metadata = data['metadata']
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Data file not found. Please check path.")

# do not delete
# r'$S_{275-295}$ $\text{ (nm}^{-1}\text{)}$'
# r'$S_{300-600}$ $\text{ (nm}^{-1}\text{)}$'
# r'$a_{\text{CDOM}}$ 412 $\text{ (m}^{-1}\text{)}$'
# r'$\log_{10}(\text{mg/m}^3)$'

df_all_years = df.copy()

DEEP = None
if DEPTH10:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from depth_cutoff import deep_mask
    DEEP = deep_mask(metadata['bathymetry'])

products = [
    'sst', 
    'chlorophyll', 
    'cdom_412', 
    'cdom_slope_275_295', 
    'cdom_slope_300_600', 
    'ssl'
]

product_info = {
    'sst': {'title': 'Sea Surface Temperature', 'unit': 'Temperature (°C)', 'log': False},
    'chlorophyll': {'title': 'Chlorophyll-a', 'unit': 'Log10 Chlorophyll-a', 'log': True},
    'cdom_412': {'title': 'CDOM 412', 'unit': r'$a_{\text{CDOM}}$ 412 $\text{ (m}^{-1}\text{)}$', 'log': False},
    'cdom_slope_275_295': {'title': 'CDOM Slope (275-295)', 'unit': r'$S_{275-295}$ $\text{ (nm}^{-1}\text{)}$', 'log': False},
    'cdom_slope_300_600': {'title': 'CDOM Slope (300-600)', 'unit': r'$S_{300-600}$ $\text{ (nm}^{-1}\text{)}$', 'log': False},
    'ssl': {'title': 'Sea Surface Level', 'unit': 'Sea Level (m)', 'log': False}
}

available_products = [p for p in products if p in df_all_years.columns]
print(f"Available products: {available_products}")

weekly_data = {p: [] for p in available_products}
df_all_years['week'] = df_all_years.index.isocalendar().week

for week_num, week_df in tqdm(df_all_years.groupby('week'), desc="Processing weeks"):
    for p in available_products:
        grids = []
        for _, row in week_df.iterrows():
            grid = row.get(p)
            if grid is not None and not (isinstance(grid, float) and np.isnan(grid)):
                grid_arr = np.array(grid, dtype=float)
                if DEEP is not None:
                    grid_arr = np.where(DEEP, grid_arr, np.nan)
                if not np.isnan(grid_arr).all():
                    grids.append(grid_arr)
        
        if grids:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                avg_grid = np.nanmean(np.stack(grids), axis=0)
                
                values = avg_grid.flatten()
                values = values[~np.isnan(values)]
                
                if product_info[p]['log']:
                    values = values[values > 0]
                    values = np.log10(values)
                
                if len(values) > 0:
                    # (week, value) pairs
                    for val in values:
                        weekly_data[p].append({'week': week_num, 'value': val})

for p in available_products:
    weekly_data[p] = pd.DataFrame(weekly_data[p])


def label_weeks_by_month(ax):
    """Replace bare ISO week numbers with calendar dates on the x-axis.

    Week bins span x = 0.5 (Jan 1) to 52.5 (end of Dec), so a day of year d sits at
    x = (d - 1) / 7 + 0.5. Major ticks mark the 1st of each month; minor ticks mark
    each weekly bin.
    """
    month_starts = pd.date_range('2001-01-01', periods=12, freq='MS')  # non-leap reference year
    ax.xaxis.set_major_locator(FixedLocator((month_starts.dayofyear - 1) / 7 + 0.5))
    ax.set_xticklabels([d.strftime('%b 1') for d in month_starts])
    ax.xaxis.set_minor_locator(FixedLocator(np.arange(1, 53)))
    ax.tick_params(axis='x', which='minor', length=2)
    ax.set_xlim(0.5, 52.5)

def plot_weekly_histograms(available_products, weekly_data, product_info):
    num_products = len(available_products)
    cols = 2 if num_products > 1 else 1
    rows = (num_products + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6 * rows))
    axes = np.atleast_1d(axes).flatten()

    for i, p in enumerate(available_products):
        ax = axes[i]
        df_p = weekly_data[p]
        
        if df_p.empty:
            ax.set_title(f"{product_info[p]['title']} - No Data")
            continue

        # Calculate bins (swap x/y for axes)
        y_bins = 50  # Now Y is the variable
        x_bins = np.arange(1, 54) - 0.5  # Now X is week

        if p == 'cdom_slope_275_295':
            range_y = [0, 0.08]
        elif p == 'cdom_slope_300_600':
            range_y = [0.015, 0.035]
        elif p == 'cdom_412':
            # Keep negative a412 retrievals: extend below 0 when the data does.
            cdom_lower = min(0.0, np.nanpercentile(df_p['value'], 1))
            cdom_upper = np.nanpercentile(df_p['value'], 98)
            if not np.isfinite(cdom_upper) or cdom_upper <= 0:
                cdom_upper = 0.1
            range_y = [cdom_lower, cdom_upper]
        else:
            range_y = [df_p['value'].min(), df_p['value'].max()]

        # Round the y range outward to clean values so bin edges and ticks line up.
        range_y = list(nice_limits(*range_y) or range_y)

        h, xedges, yedges = np.histogram2d(
            df_p['week'], df_p['value'],
            bins=[x_bins, y_bins],
            range=[[0.5, 52.5], range_y]
        )

        # Normalize each week (now along axis 0)
        h_norm = h.copy()
        for j in range(h.shape[0]):
            row_sum = h[j, :].sum()
            if row_sum > 0:
                h_norm[j, :] = h[j, :] / row_sum

        # Plot as heatmap (transpose for correct orientation)
        im = ax.imshow(
            h_norm.T,
            origin='lower', aspect='auto',
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            cmap='jet'
        )

        # ax.set_title(f"{product_info[p]['title']} (2018)", fontweight='bold')
        label_weeks_by_month(ax)
        ax.set_xlabel('Date')
        ax.set_ylabel(f"{product_info[p]['unit']}")
        ax.set_ylim(*range_y)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=NICE_STEPS))
        plt.colorbar(im, ax=ax, label='Relative Density')

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()

    file_name = "_".join(available_products)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGS_DIR / file_name, dpi=float(os.environ.get('YUC_DPI', plt.rcParams['figure.dpi'])))

plot_weekly_histograms(available_products, weekly_data, product_info)

if 'sst' in weekly_data:
    plot_weekly_histograms(['sst'], weekly_data, product_info)

if 'chlorophyll' in weekly_data:
    plot_weekly_histograms(['chlorophyll'], weekly_data, product_info)

if 'cdom_412' in weekly_data:
    plot_weekly_histograms(['cdom_412'], weekly_data, product_info)

if 'cdom_slope_275_295' in weekly_data:
    plot_weekly_histograms(['cdom_slope_275_295'], weekly_data, product_info)

if 'cdom_slope_300_600' in weekly_data:
    plot_weekly_histograms(['cdom_slope_300_600'], weekly_data, product_info)

if 'ssl' in weekly_data:
    plot_weekly_histograms(['ssl'], weekly_data, product_info)