"""Joint clinical + image dataset (Experiment E3/E5 multimodal fusion).

Pairs each patient's scaled clinical feature vector with their pooled
image embedding/tensor for use with the fusion models in
src/models/multimodal_fusion.py. Not yet implemented — depends on the
pooling strategy chosen in src/data_loader/image_dataset.py.
"""

from torch.utils.data import Dataset

from src.data_loader.clinical_dataset import load_clinical_dataset
from src.data_loader.image_dataset import CarotidImageDataset


class MultimodalCarotidDataset(Dataset):
    """Joins clinical feature vectors with patient image data by Patient_ID."""

    def __init__(self, clinical_features, patient_ids, labels, images_dir=None):
        self.clinical_features = clinical_features
        self.image_dataset = CarotidImageDataset(patient_ids, labels, images_dir=images_dir) \
            if images_dir else CarotidImageDataset(patient_ids, labels)

    def __len__(self):
        return len(self.clinical_features)

    def __getitem__(self, idx):
        raise NotImplementedError(
            "Multimodal __getitem__ not yet implemented — depends on the "
            "image pooling strategy in src/data_loader/image_dataset.py "
            "(see Experiment Outline_Task.docx Section E3/E5)."
        )
