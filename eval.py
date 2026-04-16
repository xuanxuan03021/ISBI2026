import sys
print()
from uni.downstream.eval_patch_features.linear_probe import eval_linear_probe
from uni.downstream.eval_patch_features.metrics import print_metrics
from uni.downstream.eval_patch_features.fewshot import eval_knn
import time
from uni.downstream.extract_patch_features import extract_patch_features_from_dataloader
import os
import torch
from torchvision import transforms

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
import json
from data_utils import PANDADataset
from model_utils import load_model_and_transformers, virchow_image_embed, virchow2_image_embed


def update_resize(transform, new_size):
    new_transforms = []
    for t in transform.transforms:
        if isinstance(t, transforms.Resize):
            # QUESTION: why cropping 1536
            new_transforms.append(transforms.CenterCrop(1536))
            new_transforms.append(transforms.Resize(new_size))
            # new_transforms.append(transforms.Resize((new_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True))

        elif  isinstance(t, transforms.CenterCrop):
            continue
        else:
            new_transforms.append(t)
    return transforms.Compose(new_transforms)

def delete_resizing(transform):
    new_transforms = []
    for t in transform.transforms:
        if isinstance(t, transforms.Resize):
            continue
        elif  isinstance(t, transforms.CenterCrop):
            continue
        else:
            new_transforms.append(t)
    return transforms.Compose(new_transforms)

def linear_probe_knn(train_feats,train_labels,test_feats,test_labels,model_name,resize):
    print("===============start linear_probe_knn============")

    linprobe_eval_metrics, linprobe_dump = eval_linear_probe(
        train_feats = train_feats,
        train_labels = train_labels,
        valid_feats = None ,
        valid_labels = None,
        test_feats = test_feats,
        test_labels = test_labels,
        max_iter = 1000,
        verbose= True,
    )
    knn_eval_metrics, knn_dump, proto_eval_metrics, proto_dump = eval_knn(
        train_feats = train_feats,
        train_labels = train_labels,
        test_feats = test_feats,
        test_labels = test_labels,
        center_feats = True,
        normalize_feats = True,
        n_neighbors = 20
    )
    print_metrics(linprobe_eval_metrics)
    print_metrics(knn_eval_metrics)
    print_metrics(proto_eval_metrics)


    os.makedirs("results", exist_ok=True)
    with open(f"results/{model_name}_{resize}_linprobe_eval.json", "a") as f:
        json.dump(linprobe_eval_metrics, f)
    with open(f"results/{model_name}_{resize}__knn_eval.json", "a") as f:
        json.dump(knn_eval_metrics, f)
    with open(f"results/{model_name}_{resize}__proto_eval.json", "a") as f:
        json.dump(proto_eval_metrics, f)


def load_data(dataroot='/scratch/qtq7su/Merk/CRC100k'):
    print("===============start load_data============")
    if "prostate" in dataroot:
        df = pd.read_csv(os.path.join(dataroot, 'train.csv'))
        df_train, df_test = train_test_split(df, test_size=0.2, random_state=args.seed)

        train_dataset = PANDADataset(df_train, resize, os.path.join(dataroot, "train_images"))
        test_dataset = PANDADataset(df_test, resize, os.path.join(dataroot, "train_images"))
        print(len(train_dataset), len(test_dataset))

    for item in train_dataset:
        print(item[0].shape) # [3, 896, 896]
        break


    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=4, shuffle=False, num_workers=16)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=16)
        
    return train_dataloader, test_dataloader

def extract_patch_features(model, train_dataloader,test_dataloader,model_name="UNI",prune=False, prune_layer=6,prune_ratio = 0.7, use_cls_attn = True):
    print("===============start extract_patch_features============")
    if model_name=="Virchow": 
        start = time.time()
        train_feats, train_labels = virchow_image_embed(model, train_dataloader)
        test_feats, test_labels = virchow_image_embed(model, test_dataloader)
        test_feats,train_feats = torch.Tensor(test_feats),torch.Tensor(train_feats)
        test_labels,train_labels = torch.Tensor(test_labels).type(torch.long),torch.Tensor(train_labels).type(torch.long)
        elapsed = time.time() - start
        print(f'Took {elapsed:.03f} seconds') 
    elif model_name=="Virchow2":
        start = time.time()
        train_feats, train_labels = virchow2_image_embed(model, train_dataloader)
        test_feats, test_labels = virchow2_image_embed(model, test_dataloader)
        test_feats,train_feats = torch.Tensor(test_feats),torch.Tensor(train_feats)
        test_labels,train_labels = torch.Tensor(test_labels).type(torch.long),torch.Tensor(train_labels).type(torch.long)
        elapsed = time.time() - start
        print(f'Took {elapsed:.03f} seconds')            
    else:
        start = time.time()
        # extract patch features from the train and test datasets (returns dictionary of embeddings and labels)
        train_features = extract_patch_features_from_dataloader(model, train_dataloader,prune, prune_layer,prune_ratio , use_cls_attn)
        
        test_features = extract_patch_features_from_dataloader(model, test_dataloader,prune, prune_layer,prune_ratio, use_cls_attn)
        # convert these to torch
        train_feats = torch.Tensor(train_features['embeddings'])
        train_labels = torch.Tensor(train_features['labels']).type(torch.long)
        test_feats = torch.Tensor(test_features['embeddings'])
        test_labels = torch.Tensor(test_features['labels']).type(torch.long)
        elapsed = time.time() - start
        print(f'Took {elapsed:.03f} seconds')
    return train_feats,train_labels,test_feats,test_labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation for PathoOptim")
    parser.add_argument('--model_name', type=str, default="UNI", help='name of foundation model.')
    parser.add_argument('--resize', type=int, default=448, help='Resize size.')
    parser.add_argument('--dataroot', type=str, default="/scratch/qtq7su/Merk/BACH_split", help='dataroot for the data')
    parser.add_argument('--train_name', type=str, default="train", help='dataroot for the training data')
    parser.add_argument('--test_name', type=str, default="test", help='dataroot for the test data')
    parser.add_argument('--test_ratio', type=float, default=0.2, help='ratio for split test and train for unipathno')
    parser.add_argument("--task", choices=["classification", "segmentation"], default="classification")
    parser.add_argument("--prune", action="store_true", help="Turn on experiments on unipath")
    parser.add_argument('--prune_layer', type=int, default=3, help='Resize size.')
    parser.add_argument('--prune_ratio', type=float, default=0.7, help='ratio for split test and train for unipathno')
    parser.add_argument("--use_cls_attn", action="store_true", help="")
    parser.add_argument("--visualize", action="store_true", help="")
    
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    # main(args)
    print("=== Settings ===")
    for k, v in vars(args).items():
        print(f"{k:15s}: {v}")
    print("================")

    model_name=args.model_name
    dataroot=args.dataroot
    train_name=args.train_name
    test_name=args.test_name
    resize=args.resize

    prune=args.prune
    prune_layer=args.prune_layer
    prune_ratio=args.prune_ratio
    use_cls_attn=args.use_cls_attn
    visualize=args.visualize

    #============load model and transform==============
    model, transform = load_model_and_transformers(model_name)
    #============load data==============
    if resize:
        print("now update the size of the model")
        transform=update_resize(transform,resize)
        print("after update, the size", transform)
            
    train_dataloader, test_dataloader=load_data(dataroot=dataroot)
    

    if args.task == "classification":
        #============extract features==============
        if prune and visualize:
            model.visualize = True
        train_feats,train_labels,test_feats,test_labels= extract_patch_features(model,train_dataloader,test_dataloader,model_name=model_name,prune=prune, prune_layer=prune_layer,prune_ratio = prune_ratio, use_cls_attn=use_cls_attn)

        #==========evaluate===============
        linear_probe_knn(train_feats,train_labels,test_feats,test_labels,model_name,resize)
    else:
        raise NotImplementedError

