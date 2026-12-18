'''
利用全球温度数据，计算相对于1980~2010年气候态的温度异常变化 
(1)全球平均:对比算术平均和考虑格点面积权重的结果差异； 
(2)陆地和海洋平均:对比分析温度变化差异； 
(3)逐点计算1980~2020的趋势变化，画图并完成显著性检验(p<0.05)  
(4)逐点计算2000~2010和1980~1990平均的温度差异，画出平面图并完成显著性检验。
'''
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

# 载入数据
ds = xr.open_dataset('NOAAGlobalTemp_v5.1.0_gridded_s185001_e202301_c20230208T152556.nc')
tas = ds['anom']
lat = tas['lat']
lon = tas['lon']
time = tas['time']


# 计算1980–2010年气候态
climatology = tas.sel(time=slice('1980-01', '2010-12')).mean(dim='time')

# 所有年份相对于1980–2010年气候态的异常
tas_anom_from_clim = tas - climatology

# 筛选1980–2020年用于绘图
tas_sel = tas_anom_from_clim.sel(time=slice('1980-01', '2020-12'))

# 算术平均
tas_global_arith = tas_sel.mean(dim=['lat', 'lon'])

# 面积加权平均
weights = np.cos(np.deg2rad(lat))
tas_weighted = tas_sel.weighted(weights)
tas_global_weight = tas_weighted.mean(dim=['lat', 'lon'])

# 绘图对比
plt.figure(figsize=(10, 5))
plt.plot(tas_sel['time'], tas_global_arith, label='Arithmetic Mean')
plt.plot(tas_sel['time'], tas_global_weight, label='Area-weighted Mean')
plt.title('Global Mean Temperature Anomaly (1980-2020)')
plt.xlabel('Year')
plt.ylabel('Temperature Anomaly (°C)')
plt.legend()
plt.grid()
plt.show()
'''
tas_2020 = ds['anom'].sel(time='2020-01').squeeze()
nan_ratio = np.isnan(tas_2020).sum() / tas_2020.size
print(f'2020年全球格点中NaN比例为: {nan_ratio:.2%}')
point = ds['anom'].sel(lat=39.9, lon=116.4, method='nearest')
print(point.values)
'''


'''
# 获取 cartopy 的陆地形状文件（110m 分辨率）
land_feature = cfeature.NaturalEarthFeature('physical', 'land', '110m')
land_geoms = list(land_feature.geometries())
land_gdf = gpd.GeoDataFrame(geometry=land_geoms)

# 合并成一个大多边形并做加速处理
land_union = land_gdf.unary_union
land_prep = prep(land_union)

# 判断每个格点是否在陆地上
land_mask = np.array([land_prep.contains(p) for p in points]).reshape(lats.shape)

# 保存为 land_mask.npy 以便后续重复使用
np.save("land_mask.npy", land_mask)

# 可选：快速查看陆地掩码
import matplotlib.pyplot as plt
plt.imshow(land_mask, origin='lower', cmap='gray')
plt.title("Land Mask (True=Land, False=Ocean)")
plt.show()
'''

# 提取经纬度网格
lons, lats = np.meshgrid(ds['lon'].values, ds['lat'].values)

# 构造格点位置的 Point 对象
points = [Point(lon - 180 if lon > 180 else lon, lat) for lon, lat in zip(lons.ravel(), lats.ravel())]

# 获取 Natural Earth 陆地边界
land_feature = cfeature.NaturalEarthFeature('physical', 'land', '110m')
land_geoms = list(land_feature.geometries())
land_gdf = gpd.GeoDataFrame(geometry=land_geoms)

# 合并为单一多边形
land_union = land_gdf.union_all()
prepared_land = prep(land_union)

# 生成海陆掩码
land_mask = np.array([prepared_land.contains(p) for p in points]).reshape(lats.shape)



# 筛选 1980–2020 区间用于分析
tas_anom_sel = tas_anom_from_clim.sel(time=slice('1980-01', '2020-12'))

# 纬度加权矩阵
weights = np.cos(np.deg2rad(ds['lat']))
weights_2d = weights.broadcast_like(tas_anom_sel.isel(time=0))

# 构建掩码 DataArray
land_mask_da = xr.DataArray(land_mask, coords=[ds['lat'], ds['lon']])
ocean_mask_da = ~land_mask_da

# 陆地和海洋异常提取
land_anom = tas_anom_sel.where(land_mask_da)
ocean_anom = tas_anom_sel.where(ocean_mask_da)

# 面积加权平均
land_mean = (land_anom * weights_2d).mean(dim=['lat', 'lon'], skipna=True)
ocean_mean = (ocean_anom * weights_2d).mean(dim=['lat', 'lon'], skipna=True)

# 绘图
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



'''
# 提取时间和温度异常数据
anom = ds['anom'].sel(z=0)
years = np.arange(1980, 2021)
anom_sel = anom.sel(time=anom['time.year'].isin(years))

# 生成面积权重（按纬度余弦加权）
weights = np.cos(np.deg2rad(ds['lat']))
weights_2d = weights.broadcast_like(anom_sel[0])

# 生成陆地和海洋掩码
land_mask_da = xr.DataArray(land_mask, coords=[ds['lat'], ds['lon']])
ocean_mask_da = ~land_mask_da

# 计算陆地平均温度异常（按面积权重）
land_anom = anom_sel.where(land_mask_da)
land_mean = (land_anom * weights_2d).mean(dim=['lat', 'lon'], skipna=True)

# 计算海洋平均温度异常（按面积权重）
ocean_anom = anom_sel.where(ocean_mask_da)
ocean_mean = (ocean_anom * weights_2d).mean(dim=['lat', 'lon'], skipna=True)

# 画图对比陆地和海洋平均温度异常
plt.figure(figsize=(10, 5))
plt.plot(land_mean['time'], land_mean, label='Land', color='red')
plt.plot(ocean_mean['time'], ocean_mean, label='Ocean', color='blue')
plt.axhline(0, color='gray', linestyle='--')
plt.title('Global Temperature Anomaly (1980–2020): Land vs Ocean')
plt.xlabel('Year')
plt.ylabel('Temperature Anomaly (°C)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''

'''
# 使用 z 变量构建掩码
print(np.unique(ds['z'].values))
mask_land = ds['z'] == 1
mask_ocean = ds['z'] == 0

# 筛选时间段
tas_sel = ds['anom'].sel(time=slice('1980-01', '2020-12'))

# 创建陆地和海洋数据
tas_land = tas_sel.where(mask_land)
tas_ocean = tas_sel.where(mask_ocean)

# 加权平均（考虑纬度权重）
weights = np.cos(np.deg2rad(tas_sel['lat']))
tas_land_avg = tas_land.weighted(weights).mean(dim=['lat', 'lon'])
tas_ocean_avg = tas_ocean.weighted(weights).mean(dim=['lat', 'lon'])

# 绘图对比
import matplotlib.pyplot as plt

plt.plot(tas_sel['time'], tas_land_avg, label='Land')
plt.plot(tas_sel['time'], tas_ocean_avg, label='Ocean')
plt.title('Land vs Ocean Temperature Anomaly (1980–2020)')
plt.ylabel('Temperature Anomaly (°C)')
plt.legend()
plt.grid()
plt.show()

'''


# 选择时间段并移除 NaN
tas = ds['anom'].sel(time=slice('1980', '2020')).squeeze()  
tas = tas.transpose('lat', 'lon', 'time')  

# 构造时间索引（年数）
years = np.arange(tas.sizes['time'])

# 初始化趋势和显著性数组
slope = np.full((tas.sizes['lat'], tas.sizes['lon']), np.nan)
pval = np.full_like(slope, np.nan)

# 对每个格点做线性回归
for i in range(tas.sizes['lat']):
    for j in range(tas.sizes['lon']):
        y = tas[i, j, :].values
        if np.isnan(y).all():
            continue
        result = linregress(years, y)
        slope[i, j] = result.slope
        pval[i, j] = result.pvalue

# 显著性掩码
sig_mask = pval < 0.05
nonsig_mask = ~sig_mask

'''
# 画图（只画显著点）
plt.figure(figsize=(12, 5))
plt.contourf(tas['lon'], tas['lat'], np.where(sig_mask, slope, np.nan), levels=21, cmap='coolwarm')
plt.colorbar(label='Trend (°C/year)')
plt.title('SST Trend (1980–2020, only significant p<0.05)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()
'''

# 修正坐标为 -180~180
lon_fixed = np.where(ds['lon'] > 180, ds['lon'] - 360, ds['lon'])

# 绘制趋势图
fig = plt.figure(figsize=(12, 5))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines(zorder=3)
ax.set_title('Global Surface Temperature Trend (1980–2020, p < 0.05)', fontsize=14)

# 先画不显著区域，设为灰色
nonsig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(nonsig_mask, 1, np.nan),
    cmap='Greys', vmin=0, vmax=1,
    transform=ccrs.PlateCarree(), alpha=0.1, zorder=1
)

# 设置颜色映射
vmax = np.nanmax(np.abs(slope))
vmin = -vmax
img = ax.pcolormesh(lon_fixed, ds['lat'], np.where(sig_mask, slope, np.nan),
                    transform=ccrs.PlateCarree(), cmap='bwr', vmin=vmin, vmax=vmax)

# 再画显著区域，用红蓝 colormap
sig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(sig_mask, slope, np.nan),
    cmap='bwr', vmin=vmin, vmax=vmax,
    transform=ccrs.PlateCarree(), zorder=2
)

# 色条和图例设定
cbar = plt.colorbar(img, ax=ax, orientation='vertical', shrink=0.7)
cbar.set_label('Trend (°C/year)')
gray_patch = Patch(color='gray', alpha=0.4, label='Not significant\n(p ≥ 0.05)')
ax.legend(handles=[gray_patch],
          loc='center left',
          bbox_to_anchor=(1.02, 0.08),  
          frameon=False)

#plt.legend(handles=[gray_patch], loc='lower center', bbox_to_anchor=(0.5, -0.25),
#           ncol=1, frameon=False)
'''
# 添加色条
cbar = plt.colorbar(img, ax=ax, orientation='vertical', shrink=0.7)
cbar.set_label('Trend (°C/year)')
'''

# 设置经纬度标签
ax.set_xticks(np.arange(-180, 181, 60), crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(-90, 91, 30), crs=ccrs.PlateCarree())
ax.set_xticklabels(['180°W','120°W','60°W','0°','60°E','120°E','180°E'])
ax.set_yticklabels(['90°S','60°S','30°S','0°','30°N','60°N','90°N'])

plt.tight_layout()
plt.show()




# 选择两个时间段
tas1 = ds['anom'].sel(time=slice('1980', '1990')).mean(dim='time').squeeze()
tas2 = ds['anom'].sel(time=slice('2000', '2010')).mean(dim='time').squeeze()

# 逐点差值
diff = tas2 - tas1

# 逐点显著性检验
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

# 显著性掩码
significant = pval_diff < 0.05
nonsignificant=~significant
diff_sig = np.where(significant, diff, np.nan)
'''
# 画图
plt.figure(figsize=(12, 5))
plt.contourf(ds['lon'], ds['lat'], diff_sig, levels=21, cmap='coolwarm')
plt.colorbar(label='Difference (°C)')
plt.title('Mean SST Difference (2000–2010 vs 1980–1990, p<0.05)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()
'''
# 绘制差值图
fig = plt.figure(figsize=(12, 5))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines(zorder=3)
ax.set_title('Global Surface Temperature Difference (2000–2010 vs. 1980–1990, p < 0.05)', fontsize=14)

'''
# 色条
cbar = plt.colorbar(img, ax=ax, orientation='vertical', shrink=0.7)
cbar.set_label('Temperature Difference (°C)')
'''
# 先画不显著区域，设为灰色
nonsig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(nonsignificant, 1, np.nan),
    cmap='Greys', vmin=0, vmax=1,
    transform=ccrs.PlateCarree(), alpha=0.1, zorder=1
)

# 颜色范围以 0 为中心对称
vmax = np.nanmax(np.abs(diff_sig))
vmin = -vmax
img = ax.pcolormesh(lon_fixed, ds['lat'], diff_sig,
                    transform=ccrs.PlateCarree(), cmap='bwr', vmin=vmin, vmax=vmax)



# 再画显著区域，用红蓝 colormap
sig_plot = ax.pcolormesh(
    lon_fixed, ds['lat'], np.where(significant, diff_sig, np.nan),
    cmap='bwr', vmin=vmin, vmax=vmax,
    transform=ccrs.PlateCarree(), zorder=2
)

# 色条和图例设定
cbar = plt.colorbar(sig_plot, ax=ax, orientation='vertical', shrink=0.7)
cbar.set_label('Temperature Difference (°C)')
gray_patch = Patch(color='gray', alpha=0.4, label='Not significant\n(p ≥ 0.05)')
ax.legend(handles=[gray_patch],
          loc='center left',
          bbox_to_anchor=(1.02, 0.08),  
          frameon=False)

# 经纬度标注
ax.set_xticks(np.arange(-180, 181, 60), crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(-90, 91, 30), crs=ccrs.PlateCarree())
ax.set_xticklabels(['180°W','120°W','60°W','0°','60°E','120°E','180°E'])
ax.set_yticklabels(['90°S','60°S','30°S','0°','30°N','60°N','90°N'])

plt.tight_layout()
plt.show()

