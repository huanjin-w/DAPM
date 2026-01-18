import torch
import torch.nn as nn
from transformers import BertPreTrainedModel, BertModel

def clamp_fn(x, char_vocab_size):
    return torch.clamp(x, 0, char_vocab_size-1)

class CANE(nn.Module):
    def __init__(self, char_vocab_size, embed_dim):
        super(CANE, self).__init__()
        self.char_vocab_size = char_vocab_size
        self.char_embed = nn.Embedding(char_vocab_size, embed_dim)
        self.clamp_fn = clamp_fn
        self.depthwise_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.pointwise_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        self.activation = nn.GELU() 

    def forward(self, input_ids):
        safe_ids = self.clamp_fn(input_ids, self.char_vocab_size)
        char_embeddings = self.char_embed(safe_ids)  # [bs,max_len,d_embed]

        conv_input = char_embeddings.permute(0, 2, 1)  # [bs,d_embed, max_len]

        depthwise = self.depthwise_conv(conv_input)  # [bs,d_embed, max_len]

        pointwise = self.pointwise_conv(depthwise)  # [bs,d_embed, max_len]
        conv_output = pointwise 
        conv_output = self.activation(pointwise)
        
        return conv_output.permute(0, 2, 1)  # return [bs,max_len,d_embed]

class DPC(nn.Module):
    def __init__(self, config):
        super(DPC, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        self.position_compensation = nn.Conv1d(config.hidden_size, config.hidden_size, kernel_size=3, padding=1)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.a = nn.Parameter(torch.ones(config.hidden_size))
        self.b = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, conv_output, input_ids=None, position_ids=None, token_type_ids=None):
        # 安全的word embeddings
        word_embeds = self.word_embeddings(input_ids)  # [bs,max_len,d_embed]
        
        comp_input = word_embeds.permute(0, 2, 1)  # [bs,d_embed, max_len]
        pos_comp = self.position_compensation(comp_input) # [bs,d_embed, max_len]
        word_embeds = word_embeds + pos_comp.permute(0, 2, 1) # [bs,max_len,d_embed]

        if position_ids is None:
            seq_len = input_ids.size(1)
            max_pos = self.position_embeddings.num_embeddings
            position_ids = torch.arange(seq_len, device=input_ids.device) % max_pos
        
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)  # [bs,max_len]
        
        position_embeddings = self.position_embeddings(position_ids)  # [max_len,d_embed]
        token_type_embeddings = self.token_type_embeddings(token_type_ids) # [bs,max_len,d_embed]
        
        embeddings = word_embeds + position_embeddings + token_type_embeddings  # [bs,max_len,d_embed]

        embeddings = self.LayerNorm(embeddings) 

        return self.a * self.dropout(embeddings) + self.b * conv_output

class DAPM(BertPreTrainedModel):
    def __init__(self, config):
        super(DAPM, self).__init__(config)
        # Character-level Anti-Noise
        self.cane = CANE(
            char_vocab_size=config.vocab_size,
            embed_dim=config.hidden_size
        )
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # Dynamic Position Compensation
        self.dpc = DPC(config)

        # BERT
        self.bert = BertModel(config)

        self.feature_extractor = nn.Sequential(
            nn.Linear(config.hidden_size, config.fusion_dim),
            nn.GELU(),
            nn.LayerNorm(config.fusion_dim),
            nn.Dropout(config.hidden_dropout_prob)
        )
        self.regressor = nn.Sequential(
            nn.Linear(config.fusion_dim, config.hidden_size2),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size2, config.num_classes))
        self.post_init()

    def forward(self, input_ids, attention_mask, token_type_ids=None, position_ids=None, labels=None):
        cane = self.cane(input_ids)
        
        dpc = self.dpc(
            conv_output=cane,
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids
        )

        extended_attention_mask = self.bert.get_extended_attention_mask(
            attention_mask, input_ids.shape
        ) 
        encoder_outputs = self.bert.encoder(
            dpc,  
            attention_mask=extended_attention_mask,
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )

        sequence_output = encoder_outputs.last_hidden_state
        pooled_output = sequence_output[:, 0]
        fused_features = self.feature_extractor(pooled_output)
        logits = self.regressor(fused_features)
    
        return {'label_pred': logits, 'fused_features': fused_features}