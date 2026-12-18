import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import linregress, ttest_ind
from shapely.geometry import Point
from shapely.prepared import prep
import geopandas as gpd
from matplotlib.patches import Patch

# Load data
ds = xr.open_dataset('NOAAGlobalTemp_v5.1.0_gridded_s185001_e202301_c20230208T152556.nc')
tas = ds['anom']
lat = tas['lat']
lon = tas['lon']
time = tas['time']

# Task 1: Calculate the 1980–2010 climatology
climatology = tas.sel(time=slice('1980-01', '2010-12')).mean(dim='time')
# Anomalies of all years relative to the 1980–2010 climatology
tas_anom_from_clim = tas - climatology
# Select 1980–2020 for plotting
tas_sel = tas_anom_from_clim.sel(time=slice('1980-01', '2020-12'))
# Arithmetic mean
tas_global_arith = tas_sel.mean(dim=['lat', 'lon'])
# Area-weighted mean
weights = np.cos(np.deg2rad(lat))
tas_weighted = tas_sel.weighted(weights)
tas_global_weight = tas_weighted.mean(dim=['lat', 'lon'])
# Plot
plt.figure(figsize=(10, 5))
plt.plot(tas_sel['time'], tas_global_arith, label='Arithmetic Mean')
plt.plot(tas_sel['time'], tas_global_weight, label='Area-weighted Mean')
plt.title('Global Mean Temperature Anomaly (1980-2020)')
plt.xlabel('Year')
plt.ylabel('Temperature Anomaly (°C)')
plt.legend()
plt.grid()
plt.show()

# Task 2: Extract latitude-longitude grid
lons, lats = np.meshgrid(ds['lon'].values, ds['lat'].values)
# Construct Point objects for grid cell locations
points = [Point(lon - 180 if lon > 180 else lon, lat) for lon, lat in zip(lons.ravel(), lats.ravel())]
# Get Natural Earth land boundaries
land_feature = cfeature.NaturalEarthFeature('physical', 'land', '110m')
land_geoms = list(land_feature.geometries())
land_gdf = gpd.GeoDataFrame(geometry=land_geoms)
# Merge into a single polygon
land_union = land_gdf.union_all()
prepared_land = prep(land_union)
# Generate land-ocean mask
land_mask = np.array([prepared_land.contains(p) for p in points]).reshape(lats.shape)
# Select the 1980-2020 period for analysis
tas_anom_sel = tas_anom_from_clim.sel(time=slice('1980-01', '2020-12'))
# Latitude weighting matrix
weights = np.cos(np.deg2rad(ds['lat']))
weights_2d = weights.broadcast_like(tas_anom_sel.isel(time=0))
# Build mask DataArray
land_mask_da = xr.DataArray(land_mask, coords=[ds['lat'], ds['lon']])
ocean_mask_da = ~land_mask_da
# Extract land and ocean anomalies
land_anom = tas_anom_sel.where(land_mask_da)
ocean_anom = tas_anom_sel.where(ocean_mask_da)
# Area-weighted mean
land_mean = (land_anom * weights_2d).mean(dim=['lat', 'lon'], skipna=True)
ocean_mean = (ocean_anom * weights_2d).mean(dim=['lat', 'lon'], skipna=True)
# Plot
plt.figure(figsize=(10, 5))
plt.plot(land_mean['time'], land_mean, label='Land', color='red')
plt.plot(ocean_mean['time'], ocean_mean, label='Ocean', color='blue')
plt.axhline(0, color='gray', linestyle='--')
plt.title('Temperature Anomaly Relative to 1980–2010 Climatology\nLand vs Ocean (1980–2020)')
plt.xlabel('Year')
plt.ylabel('Temperature Anomaly (°C)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Task 3: Select time period and remove NaN
tas = ds['anom'].sel(time=slice('1980', '2020')).squeeze()  
tas = tas.transpose('lat', 'lon', 'time')  
# Construct time index
years = np.arange(tas.sizes['time'])
# Initialize trend and significance arrays
slope = np.full((tas.sizes['lat'], tas.sizes['lon']), np.nan)
pval = np.full_like(slope, np.nan)
# Perform linear regression for each grid cell
for i in range(tas.sizes['lat']):
    for j in range(tas.sizes['lon']):
        y = tas[i, j, :].values
        if np.isnan(y).all():
            continue
        result = linregress(years, y)
        slope[i, j] = result.slope
        pval[i, j] = result.pvalue
# Significance mask
sig_mask = pval < 0.05
nonsig_mask = ~sig_mask
# Fix longitudes to the -180 to 180 range
lon_fixed = np.where(ds['lon'] > 180, ds['lon'] - 360, ds['lon'])
# Plot trend map
fig = plt.figure(figsize=(12, 5))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines(zorder=3)
ax.set_title(''Global Surface Temperature Trend (1980–2020, p < 0.05)', fontsize=14)
# First plot non-significant areas in gray
nonsig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(nonsig_mask, 1, np.nan),
    cmap='Greys', vmin=0, vmax=1,
    transform=ccrs.PlateCarree(), alpha=0.1, zorder=1
)
# Set colormap
vmax = np.nanmax(np.abs(slope))
vmin = -vmax
img = ax.pcolormesh(lon_fixed, ds['lat'], np.where(sig_mask, slope, np.nan),
                    transform=ccrs.PlateCarree(), cmap='bwr', vmin=vmin, vmax=vmax)
# Plot significant areas
sig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(sig_mask, slope, np.nan),
    cmap='bwr', vmin=vmin, vmax=vmax,
    transform=ccrs.PlateCarree(), zorder=2
)
# Legend
cbar = plt.colorbar(img, ax=ax, orientation='vertical', shrink=0.7)
cbar.set_label('Trend (°C/year)')
gray_patch = Patch(color='gray', alpha=0.4, label='Not significant\n(p ≥ 0.05)')
ax.legend(handles=[gray_patch],
          loc='center left',
          bbox_to_anchor=(1.02, 0.08),  
          frameon=False)
# Latitude and longitude labels
ax.set_xticks(np.arange(-180, 181, 60), crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(-90, 91, 30), crs=ccrs.PlateCarree())
ax.set_xticklabels(['180°W','120°W','60°W','0°','60°E','120°E','180°E'])
ax.set_yticklabels(['90°S','60°S','30°S','0°','30°N','60°N','90°N'])
plt.tight_layout()
plt.show()

# Task 4: Select two time periods
tas1 = ds['anom'].sel(time=slice('1980', '1990')).mean(dim='time').squeeze()
tas2 = ds['anom'].sel(time=slice('2000', '2010')).mean(dim='time').squeeze()
# Point-by-point difference
diff = tas2 - tas1
# Point-by-point significance test
from scipy.stats import ttest_ind
tas_early = ds['anom'].sel(time=slice('1980', '1990')).squeeze().transpose('lat', 'lon', 'time')
tas_late = ds['anom'].sel(time=slice('2000', '2010')).squeeze().transpose('lat', 'lon', 'time')
pval_diff = np.full((tas.sizes['lat'], tas.sizes['lon']), np.nan)
for i in range(tas.sizes['lat']):
    for j in range(tas.sizes['lon']):
        x1 = tas_early[i, j, :].values
        x2 = tas_late[i, j, :].values
        if np.isnan(x1).all() or np.isnan(x2).all():
            continue
        stat, pval = ttest_ind(x2, x1, equal_var=False, nan_policy='omit')
        pval_diff[i, j] = pval
# Significance mask
significant = pval_diff < 0.05
nonsignificant=~significant
diff_sig = np.where(significant, diff, np.nan)
# Plot difference map
fig = plt.figure(figsize=(12, 5))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines(zorder=3)
ax.set_title('Global Surface Temperature Difference (2000–2010 vs. 1980–1990, p < 0.05)', fontsize=14)
# Plot non-significant areas in gray
nonsig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(nonsignificant, 1, np.nan),
    cmap='Greys', vmin=0, vmax=1,
    transform=ccrs.PlateCarree(), alpha=0.1, zorder=1
)
# Symmetric color range centered at 0
vmax = np.nanmax(np.abs(diff_sig))
vmin = -vmax
img = ax.pcolormesh(lon_fixed, ds['lat'], diff_sig,
                    transform=ccrs.PlateCarree(), cmap='bwr', vmin=vmin, vmax=vmax)
# Plot significant areas
sig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(significant, diff_sig, np.nan),
    cmap='bwr', vmin=vmin, vmax=vmax,
    transform=ccrs.PlateCarree(), zorder=2
)
# Legend
cbar = plt.colorbar(sig_plot, ax=ax, orientation='vertical', shrink=0.7)
cbar.set_label('Temperature Difference (°C)')
gray_patch = Patch(color='gray', alpha=0.4, label='Not significant\n(p ≥ 0.05)')
ax.legend(handles=[gray_patch],
          loc='center left',
          bbox_to_anchor=(1.02, 0.08),  
          frameon=False)
# Latitude and longitude labels
ax.set_xticks(np.arange(-180, 181, 60), crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(-90, 91, 30), crs=ccrs.PlateCarree())
ax.set_xticklabels(['180°W','120°W','60°W','0°','60°E','120°E','180°E'])
ax.set_yticklabels(['90°S','60°S','30°S','0°','30°N','60°N','90°N'])
plt.tight_layout()
plt.show()
