import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.cm as cm

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register forward and backward hooks
        self.forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor, target_class=None):
        self.model.eval()
        outputs = self.model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(outputs, dim=1).item()
            
        self.model.zero_grad()
        loss = outputs[0, target_class]
        loss.backward()
        
        # Global Average Pooling on gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        # Normalize between 0 and 1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam, target_class

    def overlay_cam(self, original_image, cam, alpha=0.5):
        # Resize original image to 224x224
        orig_resized = original_image.resize((224, 224))
        orig_np = np.array(orig_resized) / 255.0
        
        # Apply colormap
        colormap = cm.get_cmap('jet')
        heatmap = colormap(cam)[:, :, :3]
        
        # Blend
        blended = (1 - alpha) * orig_np + alpha * heatmap
        blended = np.clip(blended, 0, 1)
        blended_uint8 = (blended * 255).astype(np.uint8)
        
        return Image.fromarray(blended_uint8), Image.fromarray((heatmap * 255).astype(np.uint8))

    def remove_hooks(self):
        self.forward_handle.remove()
        self.backward_handle.remove()
