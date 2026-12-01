"""Summarize the balanced 6,000-step DTU runs. Run from the delivered folder."""
import json
from pathlib import Path

import pandas as pd

out=Path(__file__).resolve().parent
root=out.parent
gc=root/'gc_ila'
ext=root/'teammate_extension'
names={
 'mixed_raw':'Raw mixed lighting','local_weak_prior':'Classical dense 5×5 (weaker prior)',
 'chroma':'Frozen CHROMA','gc_mixed':'GC-ILA, foreground fit','gc_literal':'GC-ILA, original nonwhite rule',
 'sat_only':'Saturation-mask-only control','learned_field':'Learned 5×5 predictor',
 'canonical':'Captured canonical light','oracle_grid':'5×5 fitted to canonical targets',
 'gc_clean':'GC-ILA on captured canonical light','global':'Dense global gain',
 'global_local':'Dense global + local (original prior)','affine':'Global affine',
 'sparse_local':'Sparse-match local field','sparse_local_min4':'Sparse-match local, minimum 4',
 'independent_clahe':'Independent CLAHE','oracle_grid_weak':'Target-fitted 5×5 (weaker prior)',
 'oracle_luma':'Target-assisted luminance correction','observable':'Target-assisted recoverable component',
 'complement':'Target-assisted complementary component'}
ids=['scene','arm','seed']
full=['mae_mm','opacity20','coverage']
seed=pd.read_csv(gc/'by_seed.csv')
a=seed[seed.region=='full scan'].set_index(ids)[full]
b=seed[seed.region=='object'].set_index(ids)[full].add_prefix('object_')
rgb=pd.read_csv(gc/'reconstructions.csv').set_index(ids)[['psnr_db','ssim']]
transfer=a.join(b,validate='one_to_one').join(rgb,validate='one_to_one')
# The target-assisted diagnostic was scored in the previous extension.
extra=pd.read_csv(ext/'by_seed.csv').query("scene in [63,83] and arm=='oracle_grid' and step==6000").set_index(ids)
region=pd.read_csv(ext/'support_regions_by_view.csv').rename(columns={'scan':'scene','depth_coverage':'coverage'})
obj=region.query("region=='object mask' and arm=='oracle_grid'").groupby(ids)[full].mean().add_prefix('object_')
extra=extra[full+['psnr_db']].join(obj,validate='one_to_one')
for (s,arm,k) in extra.index:
    file=root.parent/f'work/extension-runs-{s}/seed_{k}/{arm}/evaluation_6000/metrics.json'
    views=json.loads(file.read_text())['views']
    assert set(views)=={'12','19','28'}
    extra.loc[(s,arm,k),'ssim']=sum(v['heldout_rgb']['ssim'] for v in views.values())/3
transfer=pd.concat([transfer,extra])
assert transfer.index.is_unique and not transfer.isna().any().any()
assert set(transfer.reset_index().groupby(['scene','arm']).seed.apply(tuple))=={(0,1,2)}
assert len(transfer)==60
def write(frame,name):
    t=frame.reset_index()
    t.insert(1,'method',t.arm.map(names))
    assert t.method.notna().all()
    t.to_csv(out/name,index=False)
by_scene=transfer.groupby(['scene','arm']).mean()
write(by_scene,'transfer_by_scene.csv')
write(by_scene.groupby('arm').mean(),'transfer_overall.csv')
prior=pd.read_csv(root/'network_decision/by_seed.csv').query('step==6000')
extension=pd.read_csv(ext/'by_seed.csv').query('scene in [63,83] and step==6000')
old=pd.concat([prior,extension]).set_index(ids)
assert old.index.is_unique
for k in set(old.index)&set(transfer.index):
    assert abs(old.loc[k,'mae_mm']-transfer.loc[k,'mae_mm'])<.001
common=set.intersection(*(set(old.xs(s).index.get_level_values('arm')) for s in [1,6,63,83]))
cols=['mae_mm','opacity20','coverage','psnr_db','pseudo_mae_mm']
across=old.reset_index().groupby(['scene','arm'])[cols].mean().reset_index()
write(across[across.arm.isin(common)].groupby('arm')[cols].mean(),'four_scene_overall.csv')
write(across[across.scene.isin([1,6])].groupby('arm')[cols].mean(),'early_two_scene_overall.csv')
# Evaluate the existing downstream thresholds independently on both supports for each scene.
passes=[]
for arm in transfer.index.get_level_values('arm').unique():
    if arm in ['mixed_raw','gc_clean','canonical','oracle_grid']:continue
    for s in (63,83):
        raw=transfer.xs((s,'mixed_raw'),level=['scene','arm'])
        diff=transfer.xs((s,arm),level=['scene','arm'])-raw
        for prefix in ('','object_'):
            mae=diff[prefix+'mae_mm'];opacity=diff[prefix+'opacity20'].mean();cov=diff[prefix+'coverage'].mean()
            passes.append(dict(scene=s,arm=arm,region=prefix[:-1] or 'full scan',depth_gain_mm=-mae.mean(),
                positive_seeds=int((mae<0).sum()),opacity_change=opacity,coverage_change_pp=100*cov,
                passed=bool(-mae.mean()>=2 and (mae<0).sum()>=2 and opacity<=.005 and cov>=-.005)))
p=pd.DataFrame(passes)
write(p.set_index(['scene','arm','region']),'joint_criteria.csv')
print(by_scene.groupby('arm').mean().round(4).to_string())
print(pd.read_csv(out/'four_scene_overall.csv').round(3).to_string(index=False))
print(p.groupby('arm').passed.sum())
