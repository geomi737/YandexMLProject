import argparse
import copy
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2 as T

from compact import compact_model

SIZE = 112
BOUNDED = False
MODES = ('dense', 'dense_bounded', 'subcenter', 'safe', 'ssl_focused', 'control', 'type', 'parts', 'ssl', 'teacher', 'pairs', 'rerank', 'catalog', 'combined')


class FlowerModel(nn.Module):
    def __init__(self, mode, n_types):
        super().__init__()
        net = compact_model(30)
        self.encoder = net[:-3]
        self.head = net[-1]
        if mode in ('dense', 'dense_bounded'):
            from torchvision.models.densenet import DenseNet
            base = DenseNet(growth_rate=20, block_config=(4, 8, 12, 8), num_init_features=32)
            base.features.conv0 = nn.Conv2d(3,32,3,padding=1,bias=False)
            base.features.pool0 = nn.AvgPool2d(2)
            self.encoder = nn.Sequential(base.features, nn.ReLU(), nn.Conv2d(base.classifier.in_features,256,1))
        self.centers = nn.Parameter(torch.randn(30,3,256)) if mode == 'subcenter' else None
        self.kind = nn.Linear(256, n_types) if mode in ('type', 'combined') else None
        self.attention = nn.Conv2d(256, 2, 1) if mode in ('parts', 'combined') else None
        self.parts_head = nn.Linear(512, 30) if self.attention is not None else None
        self.candidate_embed = nn.Embedding(30, 64) if mode in ('rerank', 'combined') else None
        self.rerank_head = nn.Sequential(nn.Linear(320, 96), nn.ReLU(), nn.Linear(96, 1)) if self.candidate_embed is not None else None

    def forward(self, image):
        spatial = self.encoder(image).flatten(2)
        features = spatial.mean(2)
        logits = self.head(features)
        if self.centers is not None:
            similarity = torch.einsum('bd,ckd->bck',F.normalize(features,dim=-1),F.normalize(self.centers,dim=-1))
            logits = 2.4 * (similarity / 0.15).logsumexp(-1)
        if self.attention is not None:
            size = int(math.sqrt(spatial.shape[-1]))
            maps = self.attention(spatial.reshape(len(image), 256, size, size)).flatten(2).softmax(-1)
            parts = (maps @ spatial.transpose(1, 2)).flatten(1)
            logits = logits + 0.5 * self.parts_head(parts)
        return logits, features, self.kind(features) if self.kind is not None else None


def score_candidates(model, features, labels):
    expanded = features[:, None, :].expand(-1, labels.shape[1], -1)
    return model.rerank_head(torch.cat((expanded, model.candidate_embed(labels)), -1)).squeeze(-1)


def tensor(image):
    padded = ImageOps.pad(image, (SIZE, SIZE), Image.Resampling.BILINEAR, color=(124, 116, 104))
    if BOUNDED:
        scale = min(1.35, SIZE/max(image.size))
        small = image.resize(tuple(max(1,round(v*scale)) for v in image.size), Image.Resampling.BICUBIC)
        padded = Image.new('RGB',(SIZE,SIZE),(124,116,104))
        padded.paste(small,((SIZE-small.width)//2,(SIZE-small.height)//2))
    return torch.from_numpy(np.array(padded)).permute(2, 0, 1)


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def frames(root, fold):
    samples = pd.read_csv(root / 'train.csv')
    boxes = pd.read_csv(root / 'train_crop_bouquets.csv')
    attrs = pd.read_csv(root / 'train_attributes.csv')
    bouquets = pd.read_csv(root / 'train_bouquet_composition.csv')
    merged = samples.merge(boxes, validate='one_to_one').merge(attrs, validate='one_to_one')
    merged = merged.merge(bouquets[['bouquet_id','image_path']], validate='many_to_one')
    assert len(merged) == len(samples) and merged.groupby('bouquet_id').fold.nunique().max() == 1
    merged['kind'] = pd.Categorical(merged.object_type).codes
    train, valid = (merged[merged.fold != fold].reset_index(drop=True), merged[merged.fold == fold].reset_index(drop=True))
    return train, valid, merged.kind.nunique()


def crop_pixels(root, df):
    return torch.stack([tensor(read_image(root / 'train' / f'{ident}.jpg')) for ident in df.Id])


def bouquet_pixels(root, df, need_context, need_ssl, full_context=False, focused=False):
    context = torch.empty((len(df),3,SIZE,SIZE),dtype=torch.uint8) if need_context else None
    free = torch.empty((df.image_path.nunique()*9,3,SIZE,SIZE),dtype=torch.uint8) if need_ssl else None
    next_tile = 0
    rng = random.Random(64)
    for path, group in df.groupby('image_path'):
        image = read_image(root / path)
        if need_context:
            for row in group.itertuples():
                l,t,r,b = row.x_min,row.y_min,row.x_max,row.y_max
                margin = int(0.65 * max(r-l,b-t))
                x0,y0 = max(0,l-margin),max(0,t-margin)
                if full_context:
                    view, x0, y0 = image.copy(), 0, 0
                else:
                    view = image.crop((x0,y0,min(image.width,r+margin),min(image.height,b+margin)))
                width = max(2,round(min(view.size)/100))
                ImageDraw.Draw(view).rectangle((l-x0,t-y0,r-x0,b-y0), outline=(255,255,255), width=width if full_context else 2)
                context[row.Index] = tensor(view)
        if need_ssl:
            for fraction in ((0.08,0.13,0.20) if focused else (0.25, 0.4, 0.55)):
                side = round(min(image.size)*fraction)
                for _ in range(3):
                    x = rng.randint(0,image.width-side)
                    y = rng.randint(0,image.height-side)
                    free[next_tile] = tensor(image.crop((x,y,x+side,y+side)))
                    next_tile += 1
    return context, free


def acc(y, p):
    return np.mean(np.bincount(y, weights=(y == p.argmax(1))) / np.bincount(y))


def enhance(probs, kind_probs, train):
    counts = pd.crosstab(train.Target, train.kind).to_numpy()
    conditional = (counts + 0.5) / (counts.sum(1, keepdims=True) + 0.5 * counts.shape[1])
    weighted = probs * (kind_probs @ conditional.T).clip(1e-5) ** 0.35
    return weighted / weighted.sum(1, keepdims=True)


def train_run(args, mode, fold):
    global SIZE, BOUNDED
    SIZE = 144 if mode in ('dense','dense_bounded') else 112
    BOUNDED = mode == 'dense_bounded'
    use_ssl = mode in ('ssl','ssl_focused')
    torch.manual_seed(1043)
    random.seed(1043)
    train, valid, n_types = frames(args.data, fold)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_type = mode in ('type','combined')
    use_pairs = mode in ('pairs','combined')
    use_teacher = mode in ('teacher','combined')
    use_rerank = mode in ('rerank','combined')
    y = torch.tensor(train.Target.to_numpy(), device=device)
    types = torch.tensor(train.kind.to_numpy(), device=device).long()
    cache = args.output / (f'inputs_{fold}_{SIZE}_{mode}.pt' if SIZE != 112 else f'inputs_{fold}.pt')
    train_cache = mode in ('teacher','combined','ssl')
    if cache.exists():
        train_rgb, valid_rgb, context, free = torch.load(cache, weights_only=True)
    else:
        train_rgb, valid_rgb = crop_pixels(args.data, train), crop_pixels(args.data, valid)
        context, free = bouquet_pixels(args.data, train, use_teacher, use_ssl) if train_cache else (None,None)
        if not train_cache:
            torch.save((train_rgb,valid_rgb,context,free), cache)
    if (use_teacher and (context is None or args.full_context)) or (use_ssl and (free is None or mode == 'ssl_focused')):
        context, free = bouquet_pixels(args.data, train, use_teacher, use_ssl, args.full_context, mode == 'ssl_focused')
    weights = y.bincount().float().pow(-0.75)[y]
    adjustment = y.bincount().float().log() * 0.25
    if mode == 'catalog':
        extra = pd.read_csv(args.catalog)
        extra = extra[(extra.fold != fold) & extra.approved.eq(1)]
        assert set(extra.bouquet_id).isdisjoint(valid.bouquet_id)
        if len(extra) == 0:
            raise ValueError('No confirmed catalog boxes available')
        train_rgb = torch.cat((train_rgb, torch.stack([
            tensor(read_image(args.data / row.image_path).crop((row.x_min,row.y_min,row.x_max,row.y_max)))
            for row in extra.itertuples()])))
        extra_y = torch.tensor(extra.Target.to_numpy(), device=device)
        weights = torch.cat((weights, y.bincount().float().pow(-0.75)[extra_y] * 0.65))
        y = torch.cat((y, extra_y))
    partners = []
    if use_pairs:
        for i,row in enumerate(train.itertuples()):
            available = train.index[(train.bouquet_id == row.bouquet_id) & (train.Target != row.Target)]
            if len(available):
                partners.append((i,available.tolist()))
    model = FlowerModel(mode, n_types).to(device, memory_format=torch.channels_last)
    if args.initialize_compact is not None:
        if fold != 0 or use_ssl:
            raise ValueError('This checkpoint was trained on folds 1 and 2. Use fold 0 without SSL.')
        state = torch.load(args.initialize_compact,map_location=device,weights_only=True)
        original = compact_model(30)
        original.load_state_dict(state)
        model.encoder.load_state_dict(original[:-3].state_dict())
        model.head.load_state_dict(original[-1].state_dict())
    teacher = FlowerModel('control', n_types).to(device, memory_format=torch.channels_last) if use_teacher else None
    projection = nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Linear(128,96)).to(device)
    def optimizer_for(params):
        return torch.optim.AdamW(params, lr=0.001, weight_decay=0.015)
    opt = optimizer_for(model.parameters())
    geom = T.Compose([T.RandomHorizontalFlip(), T.RandomAffine(12, translate=(0.07,0.07), scale=(0.87,1.12),
        interpolation=T.InterpolationMode.BILINEAR, fill=(124,116,104)),
        T.ColorJitter(brightness=0.19,contrast=0.17,saturation=0.21,hue=0.015)])
    ssl_aug = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.55,1.0), antialias=False),
        T.RandomHorizontalFlip(), T.ColorJitter(0.35,0.3,0.3,0.04), T.RandomGrayscale(0.12)])
    def inputs(raw, augment=None):
        data = raw.to(device)
        if augment is not None:
            data = augment(data)
        return data.float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)

    def update(loss, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    steps = args.steps
    def configure(optimizer, step, total):
        warmup = min(3*steps, max(1,total//5))
        factor = (step+1)/warmup if step < warmup else 0.04+0.96*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))/2
        rate = 2e-4 if args.initialize_compact is not None and optimizer is opt else 1e-3
        for group in optimizer.param_groups:
            group['lr'] = rate*factor

    if use_ssl:
        ssl_opt = optimizer_for([*model.encoder.parameters(), *projection.parameters()])
        ssl_steps = args.ssl_epochs * steps
        for step in range(ssl_steps):
            pos = torch.randint(len(train_rgb)+len(free),(args.batch,))
            known = pos < len(train_rgb)
            raw = torch.empty((len(pos),3,SIZE,SIZE),dtype=torch.uint8)
            raw[known] = train_rgb[pos[known]]
            raw[~known] = free[pos[~known]-len(train_rgb)]
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
                view = inputs(raw,ssl_aug)
                other = inputs(raw,ssl_aug)
                if mode == 'ssl_focused':
                    side = random.randint(40,75)
                    other = F.interpolate(F.interpolate(other,size=(side,side),mode='area'),size=(SIZE,SIZE),mode='bilinear',align_corners=False)
                a,b = (F.normalize(projection(model(image)[1]).float()) for image in (view,other))
            features = torch.cat((a,b))
            sims = features @ features.T / 0.15
            sims.fill_diagonal_(-100)
            targets = (torch.arange(2*args.batch,device=device)+args.batch) % (2*args.batch)
            configure(ssl_opt,step,ssl_steps)
            update(F.cross_entropy(sims,targets),ssl_opt)
            if (step+1) % (3*steps) == 0:
                print(f'{fold} ssl pretraining {(step+1)//steps}/{args.ssl_epochs}',flush=True)
        print(f'{fold} ssl pretraining finished',flush=True)

    if teacher is not None:
        fusion = nn.Linear(512,30).to(device) if args.full_context else None
        if fusion is not None and args.initialize_compact is not None:
            teacher.encoder.load_state_dict(model.encoder.state_dict())
            teacher.head.load_state_dict(model.head.state_dict())
            with torch.no_grad():
                fusion.weight.zero_()
                fusion.bias.zero_()

        def contextual(context_view, crop_view):
            context_logits, context_features, _ = teacher(context_view)
            if fusion is None:
                return context_logits
            crop_logits, crop_features, _ = teacher(crop_view)
            return crop_logits + fusion(torch.cat((crop_features,context_features),1))

        teacher_opt = optimizer_for([*teacher.parameters(), *fusion.parameters()] if fusion is not None else teacher.parameters())
        for step in range(args.epochs*steps):
            pos = torch.multinomial(weights,args.batch,replacement=True)
            data = inputs(context[pos.cpu()],geom)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
                main_crop = inputs(train_rgb[pos.cpu()],geom) if fusion is not None else None
                logits = contextual(data,main_crop)
                loss = F.cross_entropy(logits,y[pos],label_smoothing=0.05)
            configure(teacher_opt,step,args.epochs*steps)
            update(loss,teacher_opt)
            if (step+1) % (10*steps) == 0:
                print(f'{fold} context teacher {(step+1)//steps}/{args.epochs}',flush=True)
        teacher.eval()
        with torch.no_grad():
            teacher_logits = torch.cat([contextual(inputs(v),inputs(c) if fusion is not None else None)
                                        for v,c in zip(context.split(48),train_rgb.split(48))])
            vc, _ = bouquet_pixels(args.data,valid,True,False,args.full_context)
            teacher_validation = torch.cat([contextual(inputs(v),inputs(c) if fusion is not None else None)
                                            for v,c in zip(vc.split(48),valid_rgb.split(48))])
            print(f'{fold} context teacher diagnostic {acc(valid.Target.to_numpy(),(teacher_validation-adjustment).cpu().numpy()):.4%}',flush=True)

    if mode == 'safe':
        from bouquet_crop import BouquetCrops
        extras = BouquetCrops(args.data,train,valid,safe=True)
        alternate = torch.stack([tensor(extras[i]) for i in range(len(train))])
    history = []
    best = -1
    for epoch in range(args.epochs):
        model.train()
        for step in range(steps):
            pos = torch.multinomial(weights,args.batch,replacement=True)
            if use_pairs and partners:
                first, second = zip(*[(i,random.choice(options)) for i,options in random.choices(partners,k=args.batch//4)])
                pos[-2*len(first):] = torch.tensor(first+second,device=device)
            sampled = train_rgb[pos.cpu()]
            if mode == 'safe':
                replace = torch.rand(len(pos)) < 0.5
                sampled[replace] = alternate[pos.cpu()[replace]]
            batch = inputs(sampled,geom)
            yy = y[pos]
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
                logits, features, kind = model(batch)
                loss = F.cross_entropy(logits,yy,label_smoothing=0.05)
                if use_type:
                    loss = loss + 0.35 * F.cross_entropy(kind,types[pos])
                if teacher is not None:
                    soft = (teacher_logits[pos]/2).softmax(1)
                    loss = loss + 0.4 * 4 * F.kl_div((logits.float()/2).log_softmax(1),soft,reduction='batchmean')
                if use_pairs and partners:
                    left,right = logits[-2*len(first):-len(first)],logits[-len(first):]
                    l,r = yy[-2*len(first):-len(first),None],yy[-len(first):,None]
                    loss = loss + 0.3 * (F.softplus(left.gather(1,r)-left.gather(1,l)).mean()+
                                         F.softplus(right.gather(1,l)-right.gather(1,r)).mean())/2
                if use_rerank:
                    negatives = (logits.detach().float()-adjustment).scatter(1,yy[:,None],-100).topk(3).indices
                    labels = torch.cat((yy[:,None],negatives),1)
                    scores = score_candidates(model,features,labels)
                    loss = loss + 0.35 * F.cross_entropy(scores,torch.zeros_like(yy))
            configure(opt,epoch*steps+step,args.epochs*steps)
            update(loss,opt)
        if (epoch+1)%args.eval_every and epoch+1 != args.epochs:
            continue
        model.eval()
        probs, kind_probs, representations = [], [], []
        with torch.inference_mode():
            for rgb in valid_rgb.split(48):
                batch = inputs(rgb)
                a, feats, ka = model(batch)
                b, other, kb = model(batch.flip(-1))
                probs.append((((a+b)/2-adjustment).softmax(1)).cpu())
                representations.append(((feats+other)/2).cpu())
                if ka is not None:
                    kind_probs.append(((ka+kb)/2).softmax(1).cpu())
        plain = torch.cat(probs).numpy()
        reps = torch.cat(representations)
        prob = enhance(plain,torch.cat(kind_probs).numpy(),train) if use_type else plain.copy()
        p_local = prob.copy()
        if use_rerank:
            with torch.inference_mode():
                start = torch.as_tensor(prob,device=device,dtype=torch.float32)
                labels = start.topk(3).indices
                scores = score_candidates(model,reps.to(device),labels)
                p_local = start.scatter(1,labels,start.gather(1,labels)*(0.6+1.2*scores.softmax(1))).cpu().numpy()
                p_local /= p_local.sum(1,keepdims=True)
        target = valid.Target.to_numpy()
        raw, value, reranked = (acc(target,p) for p in (plain,prob,p_local))
        history.append((epoch+1,raw,value,reranked))
        print(f'{fold} {mode} {epoch+1}/{args.epochs} {raw:.4%} {value:.4%} {reranked:.4%}',flush=True)
        stem = args.output / f'{mode}_fold{fold}_{args.epochs}'
        if value > best or epoch+1 == args.epochs:
            if value > best:
                best = value
                suffix = 'best'
            else:
                suffix = 'final'
            np.savez_compressed(stem.with_suffix(f'.{suffix}.npz'), ids=valid.Id.to_numpy(str),
                targets=target, plain=plain, prob=prob, reranked=p_local,
                kind=np.concatenate(kind_probs) if kind_probs else np.empty((len(valid),0)))
            if suffix == 'best':
                torch.save(model.state_dict(),stem.with_suffix('.pt'))
        if epoch+1 == args.epochs:
            torch.save(model.state_dict(),stem.with_suffix('.final.pt'))
        pd.DataFrame(history,columns=['epoch','plain_ba','adjusted_ba','reranked_ba']).to_csv(stem.with_suffix('.csv'),index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=['control','type','parts','ssl','teacher','pairs','rerank'])
    parser.add_argument('--folds',nargs='+',type=int,choices=range(3),default=[0])
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--ssl-epochs',type=int,default=12)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--eval-every',type=int,default=5)
    parser.add_argument('--catalog',type=Path)
    parser.add_argument('--initialize-compact',type=Path,help='Existing fold 0 compact checkpoint to fine-tune')
    parser.add_argument('--full-context',action='store_true',help='Context teacher sees the full bouquet and the crop')
    parser.add_argument('--resume',action='store_true',help='Skip experiments already finished in this output directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    for fold in args.folds:
        for mode in args.modes:
            history = args.output / f'{mode}_fold{fold}_{args.epochs}.csv'
            if args.resume and history.is_file() and pd.read_csv(history).epoch.iloc[-1] == args.epochs:
                continue
            train_run(args,mode,fold)


if __name__ == '__main__':
    main()


