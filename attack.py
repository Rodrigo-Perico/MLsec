import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18
from art.attacks.evasion import FastGradientMethod
from art.estimators.classification import PyTorchClassifier
from deepface import DeepFace
import numpy as np
from PIL import Image

# Torchvision ResNet18 (as surrogate model for attack)
model = resnet18(pretrained=True)
model.eval()

# Loss and optimizer just placeholders for ART
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Wrap in ART classifier
classifier = PyTorchClassifier(
    model=model,
    loss=loss_fn,
    optimizer=optimizer,
    input_shape=(3, 224, 224),
    nb_classes=1000,
    clip_values=(0, 1),
)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

img = Image.open("monteirolobato.jpg").convert("RGB")
x = transform(img).unsqueeze(0).numpy()  # shape (1,3,224,224)

attack = FastGradientMethod(estimator=classifier, eps=0.1)  # adjust eps
x_adv = attack.generate(x)

x_adv_img = np.transpose(x_adv[0], (1, 2, 0))
x_adv_img = np.clip(x_adv_img * 255, 0, 255).astype(np.uint8)
Image.fromarray(x_adv_img).save("adv_face.jpg")

