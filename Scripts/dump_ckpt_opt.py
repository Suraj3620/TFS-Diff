import torch, pprint
ckpt = torch.load('checkpoint/I490000_E61250_gen.pth', map_location='cpu')
pprint.pprint(ckpt.keys())          
