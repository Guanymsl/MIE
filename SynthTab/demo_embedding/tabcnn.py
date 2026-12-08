from amt_tools import tools
from amt_tools.models.common import TranscriptionModel, SoftmaxGroups
from torch import nn

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(ResBlock, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        self.batchnorm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        shortcut = x
        out = self.conv1(x)
        out = self.batchnorm(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.batchnorm(out)
        shortcut = self.shortcut(shortcut)
        out += shortcut
        return out

class TabCNN(TranscriptionModel):
    def __init__(self, dim_in, profile, in_channels=1, model_complexity=1, device='cpu'):
        super().__init__(dim_in, profile, in_channels, model_complexity, 9, device)

        self.online = False

        nf1 = 32 * self.model_complexity
        nf2 = 64 * self.model_complexity
        nf3 = nf2

        ks1 = (3, 3)
        ks2 = ks1
        ks3 = ks1

        rd1 = (2, 2)

        dp1 = 0.25
        dp2 = 0.50

        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, nf1, ks1), nn.ReLU(inplace=True), nn.Conv2d(nf1, nf2, ks2), nn.ReLU(inplace=True),
            nn.Conv2d(nf2, nf3, ks3), nn.ReLU(inplace=True), nn.MaxPool2d(rd1), nn.Dropout(dp1),
        )

        feat_map_height = (self.dim_in - 6) // 2
        feat_map_width = (self.frame_width - 6) // 2
        self.conv_embedding_size = nf3 * feat_map_height * feat_map_width

        self.fc_embedding_size = 128 * self.model_complexity

        num_groups = self.profile.get_num_dofs()
        num_classes = self.profile.num_pitches + 1

        self.dense = nn.Sequential(
            nn.Linear(self.conv_embedding_size, self.fc_embedding_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dp2),
            SoftmaxGroups(self.fc_embedding_size, num_groups, num_classes)
        )

    def toggle_online(self):
        self.online = not self.online

    def pre_proc(self, batch):
        batch = super().pre_proc(batch)

        feats = tools.tensor_to_array(batch[tools.KEY_FEATS])
        feats = tools.framify_activations(feats, self.frame_width, pad=(not self.online))
        feats = tools.array_to_tensor(feats, self.device)
        feats = feats.transpose(-2, -3)
        feats = feats.transpose(-3, -4)

        batch[tools.KEY_FEATS] = feats
        return batch

    def forward(self, feats):
        output = dict()

        batch_size = feats.size(0)
        feats = feats.reshape(-1, self.in_channels, self.dim_in, self.frame_width)
        
        embeddings = self.conv(feats)
        embeddings = embeddings.flatten(1)
        embedding_size = embeddings.size(-1)
        embeddings = embeddings.view(batch_size, -1, embedding_size)

        output[tools.KEY_TABLATURE] = self.dense(embeddings)
        return output

    def post_proc(self, batch):
        output = batch[tools.KEY_OUTPUT]

        tablature_output_layer = self.dense[-1]
        tablature_est = output[tools.KEY_TABLATURE]

        if tools.KEY_TABLATURE in batch.keys():
            tablature_ref = batch[tools.KEY_TABLATURE]
            tablature_loss = tablature_output_layer.get_loss(tablature_est, tablature_ref)
            output[tools.KEY_LOSS] = {tools.KEY_LOSS_TOTAL : tablature_loss}

        output[tools.KEY_TABLATURE] = tablature_output_layer.finalize_output(tablature_est)
        return output
