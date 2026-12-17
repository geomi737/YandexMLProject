import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from morphology import acc, enhance, frames
from pathlib import Path

root = Path(__file__).parent
train, valid, _ = frames(root.parent / 'flower-atlas-train', 0)
archive = np.load(root / 'bouquet_compact_rgb_112_fold0_300ep.features.npz')
assert np.array_equal(archive['labels'],train.Target) and np.array_equal(archive['ids'],valid.Id)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,C=0.15))
model.fit(archive['train'],train.kind)
kind = model.predict_proba(archive['valid'])
kind_recall = acc(valid.kind.to_numpy(),kind)
names = [s+'compact_rgb_112_fold0_300ep' for s in ('','bouquet_','color_bouquet_','color_intermediate_multiscale_bouquet_')]
names.append('wide_64steps_batch12_bouquet_rgb_112_fold0_60ep')
arrays = [np.load(root/(name+'.logits.npz')) for name in names]
assert all(np.array_equal(a['ids'],valid.Id) and np.array_equal(a['targets'],valid.Target) for a in arrays)
reference = np.mean([softmax(a['logits']-a['adjustment'],1) for a in arrays],0)
p = enhance(reference,kind,train)
y = valid.Target.to_numpy()
metrics = pd.DataFrame([('predicted_object_type',kind_recall),('previous_ensemble',acc(y,reference)),('ensemble_with_predicted_type',acc(y,p))],columns=['method','balanced_accuracy'])
metrics.to_csv(root/'morphology_runs'/'type_probe.csv',index=False)
print(metrics.to_string(index=False,float_format=lambda x:f'{x:.3%}'))
