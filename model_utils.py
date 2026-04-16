import timm
from timm.layers import SwiGLUPacked
from timm.data.transforms_factory import create_transform
from timm.data import resolve_data_config
import torch
from torchvision import transforms
from uni import get_encoder
from tqdm import tqdm
import numpy as np

def load_model_and_transformers(model_name='UNI'):

    print("===============start loading============",model_name)
    if model_name=="UNI2":
        device = torch.device("cuda" if torch.cuda.is_available() else "CPU")
        model, transform = get_encoder(enc_name='uni2-h', device=device)
    elif model_name=="giga_path":
        model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", cache_dir="/scratch/qtq7su/Merk/Models", dynamic_img_size=True, pretrained=True)
        transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    elif model_name=="Virchow":
        cache_dir = "Models"
        model = timm.create_model("hf-hub:paige-ai/Virchow", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU, cache_dir=cache_dir, dynamic_img_size=True)
        transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    elif model_name=="Virchow2":
        cache_dir = "Models"
        model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU, cache_dir=cache_dir, dynamic_img_size=True)
        transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

    model = model.to("cuda:0")
    model.eval()
    return model, transform


def virchow_image_embed(virchow, dataloader):
    image_features_list = []
    labels_all=[]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():

        for images, labels in tqdm(dataloader):

            images=images.to(device)
            output = virchow(images)
            class_token = output[:, 0]    # size: 1 x 1280
            patch_tokens = output[:, 1:]  # size: 1 x 256 x 1280

            # concatenate class token and average pool of patch tokens
            image_embeddings = torch.cat([class_token, patch_tokens.mean(1)], dim=-1).detach().cpu().numpy()  # size: 1 x 2560
            
            image_features_list.append(image_embeddings)
            labels_all.append(labels)

    # Concatenate all embeddings
    image_features = np.vstack(image_features_list).astype(np.float32)
    labels_all= np.concatenate(labels_all)

    print("virchow Embeddings shape:", image_features.shape)
    print("virchow Labels shape:", labels_all.shape)

    return image_features, labels_all


def virchow2_image_embed(virchow, dataloader):
    image_features_list = []
    labels_all=[]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():

        for images, labels in tqdm(dataloader):

            images=images.to(device)
            output = virchow(images)
            class_token = output[:, 0]    # size: 1 x 1280
            patch_tokens = output[:, 5:]  # size: 1 x 256 x 1280, tokens 1-4 are register tokens so we ignore those

            # concatenate class token and average pool of patch tokens
            image_embeddings = torch.cat([class_token, patch_tokens.mean(1)], dim=-1).detach().cpu().numpy()  # size: 1 x 2560
            
            image_features_list.append(image_embeddings)
            labels_all.append(labels)

    # Concatenate all embeddings
    image_features = np.vstack(image_features_list).astype(np.float32)
    labels_all= np.concatenate(labels_all)

    print("virchow2 Embeddings shape:", image_features.shape)
    print("virchow2 Labels shape:", labels_all.shape)

    return image_features, labels_all