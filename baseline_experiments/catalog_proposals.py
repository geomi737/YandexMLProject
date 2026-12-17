import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch

from compact import compact_model
from morphology import frames, read_image, tensor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--per-class',type=int,default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = compact_model(30).to(device)
    model.load_state_dict(torch.load(args.data/'bouquet_compact_rgb_112_fold0_300ep.pt',map_location=device,weights_only=True))
    model.eval()
    train, _, _ = frames(args.data,0)
    classes = pd.read_csv(args.data/'classes.csv').set_index('label_id').Target.to_dict()
    catalog = pd.read_csv(args.data/'train_bouquet_composition.csv').set_index('bouquet_id')
    preferred = ['eustoma','alstroemeria','limonium','paeonia','antirrhinum','anthurium','delphinium','matthiola']
    proposals = []
    coord = ['x_min','y_min','x_max','y_max']
    for group_id, rows in train.groupby('bouquet_id'):
        rec = catalog.loc[group_id]
        missing = [k for k in str(rec.catalog_mentions).split('|') if k in preferred and classes[k] not in set(rows.Target)]
        if not missing:
            continue
        image = read_image(args.data/rec.image_path)
        annotated = rows[coord].to_numpy()
        grid = []
        for frac in (.09,.15,.23,.34,.48):
            side = round(min(image.size)*frac)
            step = max(1,round(side * 0.6))
            for y in range(0,image.height-side+1,step):
                for x in range(0,image.width-side+1,step):
                    r,b = x+side,y+side
                    overlap = (np.minimum(r,annotated[:,2])-np.maximum(x,annotated[:,0])).clip(0)*(np.minimum(b,annotated[:,3])-np.maximum(y,annotated[:,1])).clip(0)
                    smaller = np.minimum(side**2,(annotated[:,2]-annotated[:,0])*(annotated[:,3]-annotated[:,1]))
                    if (overlap < smaller*0.35).all():
                        grid.append((x,y,r,b))
        if not grid:
            continue
        predictions = []
        for start in range(0,len(grid),64):
            batch = torch.stack([tensor(image.crop(box)) for box in grid[start:start+64]]).to(device).float()/127.5-1
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                score = (model(batch) + model(batch.flip(-1))).float().mul(0.5).softmax(1)
            predictions.append(score.cpu().numpy())
        scores = np.concatenate(predictions)
        for label in missing:
            target = classes[label]
            pos = scores[:,target].argmax()
            proposals.append((group_id,rec.image_path,int(rows.fold.iloc[0]),target,label,*grid[pos],scores[pos,target]))
    variants = pd.DataFrame(proposals,columns=['bouquet_id','image_path','fold','Target','label',*coord,'score'])
    variants = variants.sort_values('score',ascending=False).groupby('label').head(args.per_class).sort_values(['label','score'],ascending=[True,False]).reset_index(drop=True)
    variants.insert(0,'proposal',np.arange(1,len(variants)+1))
    variants['approved'] = 0
    variants.to_csv(args.output/'catalog_proposals.csv',index=False)
    for start in range(0,len(variants),16):
        sheet = Image.new('RGB',(800,680),'white')
        draw = ImageDraw.Draw(sheet)
        for pos,row in enumerate(variants.iloc[start:start+16].itertuples()):
            x,y = (pos%4)*200,(pos//4)*170
            img = read_image(args.data/row.image_path)
            box = (row.x_min,row.y_min,row.x_max,row.y_max)
            crop = ImageOps.contain(img.crop(box),(112,128))
            sheet.paste(crop,(x,y+21))
            ImageDraw.Draw(img).rectangle(box,outline='yellow',width=max(4,img.width//100))
            thumb = ImageOps.contain(img,(80,100))
            sheet.paste(thumb,(x+116,y+23))
            draw.text((x,y+4),f'{row.proposal} {row.label} {row.score:.2f}',fill='black')
        sheet.save(args.output/f'catalog_{start//16+1}.jpg',quality=92)
    print(f'{len(variants)} selected of {len(proposals)} catalog proposals',flush=True)


if __name__ == '__main__':
    main()
