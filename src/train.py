import os, time, copy, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from model import UNet
from data import ToothDataset, load_adult_data

def combined_loss(logits, targets):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum((1,2,3))
    denom = probs.sum((1,2,3)) + targets.sum((1,2,3))
    dice = (2*inter + 1e-6)/(denom + 1e-6)
    return bce + (1-dice.mean())

def metric_batch(logits, targets):
    pred = (torch.sigmoid(logits) >= .5).float()
    inter = (pred*targets).sum((1,2,3))
    ps, ts = pred.sum((1,2,3)), targets.sum((1,2,3))
    dice = (2*inter+1e-6)/(ps+ts+1e-6)
    iou = (inter+1e-6)/(ps+ts-inter+1e-6)
    return dice, iou

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ds=[]; js=[]
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        d,j=metric_batch(model(x),y)
        ds.extend(d.cpu().tolist()); js.extend(j.cpu().tolist())
    return float(np.mean(ds)),float(np.mean(js))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--epochs",type=int,default=5)
    ap.add_argument("--ss-epochs",type=int,default=3)
    ap.add_argument("--batch-size",type=int,default=4)
    args=ap.parse_args()
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Random Seed: {SEED}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results",exist_ok=True); os.makedirs("checkpoints",exist_ok=True)
    print("Device:",device)
    print(f"Training configuration: epochs={args.epochs}, semi_supervised_epochs={args.ss_epochs}, batch_size={args.batch_size}")
    X,Y,Xu=load_adult_data()
    Xtr,Xtmp,Ytr,Ytmp=train_test_split(X,Y,test_size=.30,random_state=42)
    Xv,Xte,Yv,Yte=train_test_split(Xtmp,Ytmp,test_size=.50,random_state=42)
    tr=DataLoader(ToothDataset(Xtr,Ytr),batch_size=args.batch_size,shuffle=True)
    va=DataLoader(ToothDataset(Xv,Yv),batch_size=args.batch_size,shuffle=False)
    te=DataLoader(ToothDataset(Xte,Yte),batch_size=args.batch_size,shuffle=False)
    ul=DataLoader(ToothDataset(Xu),batch_size=args.batch_size,shuffle=True)
    model=UNet().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    best=-1; history=[]
    for ep in range(args.epochs):
        model.train(); losses=[]; start=time.time()
        for x,y in tr:
            x,y=x.to(device),y.to(device); opt.zero_grad()
            loss=combined_loss(model(x),y); loss.backward(); opt.step(); losses.append(loss.item())
        vd,vi=evaluate(model,va,device)
        history.append({"epoch":ep+1,"train_loss":np.mean(losses),"val_dice":vd,"val_iou":vi,"seconds":time.time()-start})
        print(f"Baseline {ep+1}: loss={np.mean(losses):.4f} val_dice={vd:.4f} val_iou={vi:.4f}")
        if vd>best:
            best=vd; torch.save(model.state_dict(),"checkpoints/unet_baseline_best.pth")
    pd.DataFrame(history).to_csv("results/baseline_training_log.csv",index=False)
    teacher=UNet().to(device); teacher.load_state_dict(torch.load("checkpoints/unet_baseline_best.pth",map_location=device)); teacher.eval()
    for p in teacher.parameters(): p.requires_grad=False
    baseline=UNet().to(device); baseline.load_state_dict(teacher.state_dict())
    base_d,base_i=evaluate(baseline,te,device)
    final=[{"Model":"Supervised U-Net","Test Dice":base_d,"Test IoU":base_i}]
    for threshold,tag in [(0.90,"090"),(0.95,"095")]:
        student=UNet().to(device); student.load_state_dict(teacher.state_dict())
        optimizer=torch.optim.Adam(student.parameters(),lr=1e-4); log=[]
        for ep in range(args.ss_epochs):
            student.train(); labelled_iter=iter(tr); losses=[]; accepted=[]; start=time.time()
            for ux in ul:
                try: x,y=next(labelled_iter)
                except StopIteration:
                    labelled_iter=iter(tr); x,y=next(labelled_iter)
                x,y,ux=x.to(device),y.to(device),ux.to(device)
                with torch.no_grad():
                    prob=torch.sigmoid(teacher(ux))
                    conf=torch.maximum(prob,1-prob)
                    valid=(conf>=threshold).float()
                    pseudo=(prob>=.5).float()
                optimizer.zero_grad()
                sup=combined_loss(student(x),y)
                logits=student(ux)
                pix=nn.functional.binary_cross_entropy_with_logits(logits,pseudo,reduction="none")
                unsup=(pix*valid).sum()/valid.sum().clamp(min=1)
                loss=sup+.5*unsup; loss.backward(); optimizer.step()
                losses.append(loss.item()); accepted.append(valid.mean().item())
            vd,vi=evaluate(student,va,device)
            log.append({"epoch":ep+1,"train_loss":np.mean(losses),"val_dice":vd,"val_iou":vi,
                        "accepted_pixel_fraction":np.mean(accepted),"seconds":time.time()-start})
            print(f"Threshold {threshold:.2f} epoch {ep+1}: val_dice={vd:.4f} val_iou={vi:.4f}")
        pd.DataFrame(log).to_csv(f"results/semisupervised_{tag}_log.csv",index=False)
        torch.save(student.state_dict(),f"checkpoints/student_{tag}.pth")
        td,ti=evaluate(student,te,device)
        final.append({"Model":f"Semi-Supervised U-Net ({threshold:.2f})","Test Dice":td,"Test IoU":ti})
    pd.DataFrame(final).to_csv("results/reproduced_comparison.csv",index=False)
    print(pd.DataFrame(final).to_string(index=False))
    print("Note: fresh run; results may differ slightly from archived Colab run.")

if __name__=="__main__": main()
