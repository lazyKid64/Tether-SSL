import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class InContextClassifier(nn.Module):
    """
    In-Context Learning classifier that uses positional encodings for few-shot learning.
    """
    def __init__(self, n_layers=2, n_categories=2, kernel='linear', pe_dim=4, device=None,use_ff=False):
        super().__init__()
        
        # Device handling
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        # Basic settings
        self.n_layers = n_layers
        self.pe_dim = pe_dim
        self.n_categories = n_categories
        self.n_outputs = n_categories
        self.kernel = kernel
        
        # Initialize transformation matrices as nn.Parameters
        # Start with identity/zero blocks and convert to Parameters
        W_Q = torch.zeros((pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        W_K = torch.zeros((pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        W_V = torch.zeros((pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        
        # Identity matrices for feature transformations
        W_Q[:pe_dim, :pe_dim] = torch.eye(pe_dim).to(self.device)
        W_K[:pe_dim, :pe_dim] = torch.eye(pe_dim).to(self.device)
        
        # Scale value transformations
        W_V[pe_dim:pe_dim+self.n_outputs, pe_dim:pe_dim+self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
        
        # Convert to learnable parameters
        self.W_Q = nn.Parameter(W_Q, requires_grad=True)
        self.W_K = nn.Parameter(W_K, requires_grad=True)
        self.W_V = nn.Parameter(W_V, requires_grad=True)

        # Initialize learnable parameters
        # self.M = nn.Parameter(torch.randn(self.n_outputs, self.n_outputs).to(self.device) * 0.1, requires_grad=True)
        self.alpha = nn.Parameter(torch.tensor(1000.0).to(self.device), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor(1e-1).to(self.device), requires_grad=True)
        self.kernel_param = nn.Parameter(torch.ones(1).to(self.device), requires_grad=True)
        self.P = nn.Parameter(torch.eye(self.pe_dim + 2 * self.n_outputs, self.pe_dim + 2 * self.n_outputs).to(self.device) * 0.1, requires_grad=True)
        # Initialize projection matrix P
        # self.P = torch.zeros((self.pe_dim + 2*self.n_outputs, self.pe_dim + 2*self.n_outputs)).to(self.device)
        # self.P = torch.rand(self.pe_dim + 2 * self.n_outputs).to(self.device)
        # self.P[self.pe_dim:self.pe_dim+self.n_outputs, self.pe_dim:self.pe_dim+self.n_outputs] = -nn.Parameter(torch.randn(self.n_outputs, self.n_outputs).to(self.device) * 0.1, requires_grad=True)
        # self.P[self.pe_dim + self.n_outputs:, self.pe_dim:self.pe_dim + self.n_outputs] = torch.eye(self.n_outputs).to(self.device)


        # Initialize initial embedding matrix
        self.embedding_matrix = nn.Parameter(torch.eye(self.n_outputs, n_categories).to(self.device), requires_grad=True)
        
        self.use_ff= use_ff
        # print(use_ff)
        ff_hidden_size = 10 
        num_ff_layers = 2
        shared_weights = False
        self.ff_hidden_size = ff_hidden_size
        self.num_ff_layers = num_ff_layers
        # Initialize FF weights
        ff_weight_list = []
        self.shared_weights = shared_weights
        # import pdb
        # pdb.set_trace()
        for ff_layer in range(self.n_layers):
            if (shared_weights and ff_layer>=1):
                # import pdb
                # pdb.set_trace()
                # input layer
                # layer_list = [nn.Linear(2 * self.n_outputs, self.ff_hidden_size, bias=True)]

                # # hidden layers
                # for _ in range(self.num_ff_layers - 1):
                #     layer_list.append(nn.Linear(self.ff_hidden_size, self.ff_hidden_size, bias=True))

                # # output layer
                # layer_list.append(nn.Linear(self.ff_hidden_size,  self.n_outputs, bias=True))

                ff_weight_list.append(nn.ModuleList(layer_list))
            else:
                # input layer
                layer_list = [nn.Linear(2 * self.n_outputs, self.ff_hidden_size, bias=True)]

                # hidden layers
                for _ in range(self.num_ff_layers - 1):
                    layer_list.append(nn.Linear(self.ff_hidden_size, self.ff_hidden_size, bias=True))

                # output layer
                layer_list.append(nn.Linear(self.ff_hidden_size,  self.n_outputs, bias=True))

                ff_weight_list.append(nn.ModuleList(layer_list))

        self.ff_weights = nn.ModuleList(ff_weight_list)


    def _encode_labels(self, labels):
        """Encode labels into one-hot vectors"""
        encoded = F.one_hot(labels, num_classes=self.n_categories).to(self.device)
        return encoded

    def get_attention_scores(self, Q, K):
        """Compute attention scores based on kernel type"""
        if self.kernel == 'linear':
            return self.kernel_param * torch.einsum('bdi,bdj->bij', Q, K)
        elif self.kernel == 'exp':
            scores = torch.einsum('bdi,bdj->bij', Q, K)
            return torch.exp(scores / self.kernel_param)
        elif self.kernel == 'rbf':
            diff = Q.unsqueeze(-1) - K.unsqueeze(-2)
            sqdist = torch.sum(diff ** 2, dim=1)
            return torch.exp(-sqdist / (2 * self.kernel_param ** 2))
        elif self.kernel == 'softmax':
            scores = torch.einsum('bdi,bdj->bij', Q, K) / math.sqrt(Q.size(1))
            return F.softmax(scores, dim=-1)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel}")

    def attention_layer(self, query_encoded, context_encoded, P):
        """
        GDPP (General Differentiable Pattern Predictor) attention mechanism
        
        Args:
            query_encoded: Encoded query features
            context_encoded: Encoded context features
            P: Projection matrix
            
        Returns:
            Updated context after attention
        """
        n_context = context_encoded.shape[-2]
        
        Q = torch.matmul(self.W_Q, query_encoded)
        K = torch.matmul(self.W_K, context_encoded)
        
        attention_weights = self.get_attention_scores(Q, K)
        V = torch.matmul(self.alpha * self.W_V, context_encoded)
        
        attention_weights = attention_weights.unsqueeze(2)
        context = V.unsqueeze(1) * attention_weights
        if self.kernel != 'softmax':
            context = context * 1 / n_context
        context = torch.sum(context, dim=-1)
        
        context = context.permute(0, 2, 1)
        # return context
        return torch.matmul(P, context)

    def feedforward(self, h, layer):
        # from shape (batch_size, 2 * emb_size, n + 1) to (batch_size, n + 1, 2 * emb_size)
        h_out = h.permute(0, 2, 1)
        for ff_layer in range(self.num_ff_layers):
            # import pdb
            # pdb.set_trace()
            h_out = self.ff_weights[layer][ff_layer](h_out)
            h_out = F.gelu(h_out)

        h_out = self.ff_weights[layer][-1](h_out)

        # from shape (batch_size, n + 1, hidden_size) to (batch_size, emb_size, n + 1)
        return h_out.permute(0, 2, 1)

    def _prepare_inputs(self, pe_features, labels=None):
        """
        Prepare inputs for GDPP attention
        
        Args:
            pe_features: Positional encoding features
            labels: Labels for the context points (if available)
            
        Returns:
            Encoded vectors combining PE features and label information
        """
        batch_size = pe_features.shape[0]
        n_samples = pe_features.shape[1]
        
        if labels is None:
            one_hot_yi = torch.zeros(batch_size, n_samples, self.n_categories).to(self.device)
            centered_yi = one_hot_yi - (1 / self.n_categories)
        else:
            encoded = self._encode_labels(labels)
            centered_yi = encoded - 1 / self.n_categories

        encoded_vectors = torch.cat([
            pe_features,
            torch.matmul(self.embedding_matrix, centered_yi.transpose(1, 2)).transpose(1, 2),
            torch.zeros(batch_size, n_samples, self.n_outputs).to(self.device)
        ], dim=2)
        
        return encoded_vectors

    def forward(self, pe_features, labels=None, context_indices=None, query_indices=None):
        """
        Forward pass implementing GDPP logic
        
        Args:
            pe_features: Positional encoding features
            labels: Labels for the data points
            context_indices: Indices of the context points (labeled)
            query_indices: Indices of the query points (to predict)
            
        Returns:
            Predictions for the query points
        """
        if labels is None or context_indices is None:
            return torch.ones(len(pe_features), self.n_outputs).to(self.device) / self.n_categories

        batch_size = pe_features.shape[0]
        n_samples = pe_features.shape[1]
        
        # Prepare context and query data
        context_pe = pe_features[torch.arange(batch_size).unsqueeze(-1), context_indices]
        context_labels = labels.gather(-1, context_indices)
        query_pe = pe_features[torch.arange(batch_size).unsqueeze(-1), query_indices]
        
        # Prepare inputs
        context_z = self._prepare_inputs(context_pe, context_labels)
        query_z = self._prepare_inputs(query_pe)
        
        # Concatenate for full processing
        full_z = torch.cat([context_z, query_z], dim=1).transpose(1, 2)
        context_z = context_z.transpose(1, 2)
        
        # Initialize predictions
        current_h = torch.ones([batch_size, n_samples, self.n_outputs]).to(self.device) / self.n_categories
        # print(self.n_layers)
        # Apply multiple layers of attention
        for layer_idx in range(self.n_layers):
            attention_output = self.attention_layer(full_z, context_z, self.P)
            full_z = attention_output + full_z
            context_z = context_z + attention_output[:, :, :context_z.size(2)]
            
            if self.use_ff:
                ff_output = self.feedforward(full_z[:, -2 * self.n_outputs:, :], layer_idx)
                # ff_output = ff_output.transpose(1, 2)
                full_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] = full_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] + ff_output
                context_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] = context_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :]  + ff_output[:, :, :context_z.size(2)]

        # Extract final predictions
        predictions = full_z[:, -self.n_outputs:, :]
        import pdb
        # pdb.set_trace()
        # print(self.embedding_matrix)
        return predictions

    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices):
        """
        Training step for the ICL model
        
        Args:
            pe_features: Positional encoding features [batch_size, n_samples, pe_dim]
            labels: Labels for the data points [batch_size, n_samples]
            labeled_indices: Indices of labeled points [batch_size, n_labeled]
            context_indices: Indices of context points [batch_size, context_size]
            query_indices: Indices of query points [batch_size, query_size]
            
        Returns:
            total_loss: Combined loss
            context_loss: Loss on context points
            query_loss: Loss on query points
            query_accuracy: Accuracy on query points
            query_pred_labels: Predicted labels for query points
        """
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        # import pdb
        # pdb.set_trace()
        labels_after = labels.gather(-1, labeled_indices)
        # import pdb
        # pdb.set_trace()
        # Get predictions
        out = self.forward(labeled_pe_features, labels_after, context_indices, query_indices)
        # import pdb
        # pdb.set_trace()
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        softmax_input = softmax_input.squeeze(-1)
        predicted_y_probabilities = torch.softmax(softmax_input, dim=1)
        predicted_logits = predicted_y_probabilities.squeeze(-1).float()
        
        # Split predictions for context and query
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get corresponding labels
        context_labels = labels_after.gather(-1, context_indices)
        query_labels = labels_after.gather(-1, query_indices)
        import pdb
        # pdb.set_trace()
        # Compute losses
        criterion = nn.CrossEntropyLoss()
        
        # Reshape logits for CrossEntropyLoss
        context_pred = context_pred.permute(0, 2, 1)  # [batch_size, context_size, n_categories]
        query_pred = query_pred.permute(0, 2, 1)      # [batch_size, query_size, n_categories]
        
        # Flatten batch and samples dimensions
        context_pred = context_pred.reshape(-1, self.n_categories)  # [batch_size*context_size, n_categories]
        query_pred = query_pred.reshape(-1, self.n_categories)      # [batch_size*query_size, n_categories]
        context_labels = context_labels.reshape(-1)                  # [batch_size*context_size]
        query_labels = query_labels.reshape(-1)                     # [batch_size*query_size]
        
        # Compute losses
        context_loss = criterion(context_pred, context_labels)
        query_loss = criterion(query_pred, query_labels)
        

        # print
        # Combine losses
        total_loss = context_size / n_labeled * context_loss + query_size / n_labeled * query_loss
        
        # Compute accuracy on query predictions
        pred_categories = query_pred.argmax(dim=-1)  # [batch_size*query_size]
        query_accuracy = (pred_categories == query_labels).float().mean()
        
        # Reshape predicted categories back to original shape
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        

        query_loss = query_loss

        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels
    
    def save_model(self, path):
        """Save model weights"""
        torch.save(self.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path, map_location=None):
        """Load model weights"""
        if map_location is None:
            map_location = self.device
            
        try:
            self.load_state_dict(torch.load(path, map_location=map_location))
            print(f"Model loaded from {path}")
            return True
        except Exception as e:
            print(f"Failed to load model from {path}: {e}")
            return False

class InContextClassifier_Ori(nn.Module):
    def __init__(self, n_layers=2, n_categories=2, kernel='linear', pe_dim=4, use_ff=False, n_outputs=5,heads=1,use_ct=False,ff_hidden_size=10,num_ff_layers=2,shared_weights=False,one_hot_em=False):
        super().__init__()
        # Basic settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cuda")
        self.n_layers = n_layers
        self.pe_dim = pe_dim
        self.n_categories = n_categories
        self.n_outputs = n_categories
        self.kernel = kernel
        # self.kernel ='rbf'
        self.use_ff = use_ff
        self.heads = heads
        self.use_ct  = use_ct

        # Initialize transformation matrices for self attention
        self.W_Q = torch.zeros((heads,pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        self.W_K = torch.zeros((heads,pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        self.W_V = torch.zeros((heads,pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        self.W_O = torch.zeros((pe_dim + 2*self.n_outputs),heads * (pe_dim + 2*self.n_outputs)).to(self.device)
        
        # Initialize query and key matrices for cross-attention (from TransformerGDInterleaved)
        self.W_Q_cross = torch.zeros((heads, pe_dim + 2 * self.n_outputs, pe_dim + 2 * self.n_outputs)).to(self.device)
        self.W_K_cross = torch.zeros((heads, pe_dim + 2 * self.n_outputs, self.n_outputs)).to(self.device)
        self.W_V_cross = torch.zeros((heads, pe_dim + 2 * self.n_outputs, self.n_outputs)).to(self.device)
        self.W_O_cross = torch.zeros((pe_dim + 2*self.n_outputs),heads * (pe_dim + 2*self.n_outputs)).to(self.device)
        
        # self.W_O
        # nn.init.kaiming_normal_(self.W_O, mode='fan_in', nonlinearity='relu')
        for head in range(heads):
            # Identity matrices for feature transformations (self attention)
            self.W_Q[head,:pe_dim, :pe_dim] = torch.eye(pe_dim).to(self.device)
            self.W_K[head,:pe_dim, :pe_dim] = torch.eye(pe_dim).to(self.device)
            self.W_V[head,pe_dim:pe_dim+self.n_outputs, pe_dim:pe_dim+self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
            # W_O
            self.W_O[:,head * (pe_dim + 2*self.n_outputs):(head+1) * (pe_dim + 2*self.n_outputs)] = torch.eye((pe_dim + 2*self.n_outputs)).to(self.device)

            # Set up cross attention components like in TransformerGDInterleaved
            self.W_Q_cross[head, -self.n_outputs:, -self.n_outputs:] = torch.eye(self.n_outputs).to(self.device)
            self.W_K_cross[head, -self.n_outputs:] = torch.eye(self.n_outputs).to(self.device)
            self.W_V_cross[head, pe_dim:-self.n_outputs] = torch.eye(self.n_outputs).to(self.device)

            self.W_O_cross[:,head * (pe_dim + 2*self.n_outputs):(head+1) * (pe_dim + 2*self.n_outputs)] = torch.eye((pe_dim + 2*self.n_outputs)).to(self.device)
        # Initialize learnable parameters
        self.M = nn.Parameter(torch.randn(self.n_outputs, self.n_outputs).to(self.device) * 0.1)
        self.alpha = nn.Parameter(torch.tensor(1000.0), requires_grad=True)
        self.kernel_param = nn.Parameter(torch.ones(1), requires_grad=True)
        self.P_2 = torch.eye(self.pe_dim + 2*self.n_outputs).to(self.device)
        # Initialize initial embedding matrix
        if (one_hot_em==True):
            self.embedding_matrix = nn.Parameter(
                torch.eye(self.n_outputs, n_categories).to(self.device),
                requires_grad=False
            )
        else:
            self.embedding_matrix = nn.Parameter(torch.randn(self.n_outputs, n_categories).to(self.device))

        # Initialize feedforward layers
        # if self.use_ff:
        #     self.ff_layers = nn.ModuleList([
        #         nn.ModuleList([
        #             nn.Linear(self.n_outputs, self.n_outputs, bias=False),
        #             nn.Linear(self.n_outputs, self.n_outputs, bias=False)
        #         ]) for _ in range(self.n_layers)
        #     ])
        # use_ff = use_ff
        # use_ff = 
        
        self.ff_hidden_size = ff_hidden_size
        self.num_ff_layers = num_ff_layers
        # Initialize FF weights
        ff_weight_list = []
        self.shared_weights = shared_weights
        # import pdb
        # pdb.set_trace()
        for ff_layer in range(self.n_layers):
            if (shared_weights and ff_layer>=1):
                # import pdb
                # pdb.set_trace()
                # input layer
                # layer_list = [nn.Linear(2 * self.n_outputs, self.ff_hidden_size, bias=True)]

                # # hidden layers
                # for _ in range(self.num_ff_layers - 1):
                #     layer_list.append(nn.Linear(self.ff_hidden_size, self.ff_hidden_size, bias=True))

                # # output layer
                # layer_list.append(nn.Linear(self.ff_hidden_size,  self.n_outputs, bias=True))

                ff_weight_list.append(nn.ModuleList(layer_list))
            else:
                # input layer
                layer_list = [nn.Linear(2 * self.n_outputs, self.ff_hidden_size, bias=True)]

                # hidden layers
                for _ in range(self.num_ff_layers - 1):
                    layer_list.append(nn.Linear(self.ff_hidden_size, self.ff_hidden_size, bias=True))

                # output layer
                layer_list.append(nn.Linear(self.ff_hidden_size,  self.n_outputs, bias=True))

                ff_weight_list.append(nn.ModuleList(layer_list))

        self.ff_weights = nn.ModuleList(ff_weight_list)

    def _encode_labels(self, labels):
        """Encode labels into one-hot vectors"""
        encoded = F.one_hot(labels, num_classes=self.n_categories).to(self.device)
        return encoded

    def get_attention_scores(self, Q, K, valid_mask=None):

        # for head in n_heads:
        """Compute attention scores with optional valid mask"""
        if self.kernel == 'linear':
            scores = self.kernel_param * torch.einsum('bdi,bdj->bij', Q, K)
        elif self.kernel == 'rbf':
            diff = Q.unsqueeze(-1) - K.unsqueeze(-2)
            sqdist = torch.sum(diff ** 2, dim=1)
            scores = torch.exp(-sqdist / (2 * self.kernel_param ** 2))
        elif self.kernel == 'exp':
            scores = torch.einsum('bdi,bdj->bij', Q, K)
        else:  # default to scaled dot-product
            scores = torch.einsum('bdi,bdj->bij', Q, K)
            scores = scores / math.sqrt(Q.size(1))
        if valid_mask is not None:
            attention_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
            scores = scores.masked_fill(~attention_mask, float('-inf'))
        
        if self.kernel == 'softmax':
            scores = F.softmax(scores, dim=-1)
        if self.kernel == 'exp':
            return torch.exp(scores / self.kernel_param)
        return scores

    def cross_attention(self, key, query,value):
        """Cross attention mechanism from TransformerGDInterleaved"""
        # Transform inputs
        heads_output = []
        for h in range(self.heads):
            import pdb
            # pdb.set_trace()
            Q = torch.einsum("hid,bdm->bhim", self.W_Q_cross[h].unsqueeze(0), query)

            K = torch.einsum("hid,dn->hin", self.W_K_cross[h].unsqueeze(0), key)
            V = torch.einsum("hid,dn->hin", self.W_V_cross[h].unsqueeze(0), value)
            
            # Compute attention scores
            scores = torch.einsum('bhim,hin->bhmn', Q, K)
            scores = F.softmax(scores, dim=-1)

            # Apply attention
            attn = torch.einsum("hin,bhmn->bhim", V, scores)

            # # Apply projection (simplified from original)
            # P = torch.eye(query.size(1)).to(self.device)
            # P[self.pe_dim + self.n_outputs:-self.n_outputs, 
            #   self.pe_dim + self.n_outputs:-self.n_outputs] = self.M
            
            output = torch.einsum("ji,bhim->bjm", self.P_2, attn)
            heads_output.append(output)
        # Concatenate heads and apply layer-specific output projection
        multi_head_output = torch.cat(heads_output, dim=1)
        import pdb
        # pdb.set_trace()
        output = torch.matmul(self.W_O_cross.unsqueeze(0), multi_head_output)
        return output

    def attention_layer(self, query_encoded, context_encoded, P, valid_mask):
        """GDPP self-attention mechanism"""
        n_context = context_encoded.shape[-2]
        heads_output = []
        for h in range(self.heads):
            # Self attention
            Q = torch.matmul(self.W_Q[h], query_encoded)
            K = torch.matmul(self.W_K[h], context_encoded)
            # torch.matmul(query_encoded,self.W_Q[layer_idx][h])
            attention_weights = self.get_attention_scores(Q, K, valid_mask)
            V = torch.matmul(self.alpha * self.W_V[h], context_encoded)
            
            attention_weights = attention_weights.unsqueeze(2)
            context = V.unsqueeze(1) * attention_weights
            if self.kernel != 'softmax':
                context = context * 1 / n_context
            context = torch.sum(context, dim=-1)
            context = context.permute(0, 2, 1)
            
            # Apply self attention result
            head_context = torch.matmul(P, context)
            heads_output.append(head_context)

        # Concatenate heads and apply layer-specific output projection
        multi_head_output = torch.cat(heads_output, dim=1)
        # import pdb
        # pdb.set_trace()
        output = torch.matmul(self.W_O, multi_head_output)
        # torch.matmul(multi_head_output, self.W_O)
        import pdb
        # pdb.set_trace()
        # output = multi_head_output
        return output
    def _prepare_inputs(self, pe_features, labels=None):
        """Prepare inputs for attention"""
        batch_size = pe_features.shape[0]
        n_samples = pe_features.shape[1]
        
        if labels is None:
            one_hot_yi = torch.zeros(batch_size, n_samples, self.n_categories).to(self.device)
            centered_yi = one_hot_yi - (1 / self.n_categories)
        else:
            encoded = self._encode_labels(labels)
            centered_yi = encoded - 1 / self.n_categories

        encoded_vectors = torch.cat([
            pe_features,
            torch.matmul(self.embedding_matrix, centered_yi.transpose(1, 2)).transpose(1, 2),
            torch.zeros(batch_size, n_samples, self.n_outputs).to(self.device)
        ], dim=2)
        # nvn
        return encoded_vectors

    def forward(self, pe_features, labels=None, context_indices=None, query_indices=None, valid_mask=None):
        """Forward pass implementing GDPP logic with cross attention"""
        # print('self.embedding_matrix',self.embedding_matrix)
        if labels is None or context_indices is None:
            return torch.ones(len(pe_features), self.n_outputs).to(self.device) / self.n_categories

        batch_size = pe_features.shape[0]
        n_samples = pe_features.shape[1]
        
        # Initialize projection matrix P
        P = torch.zeros((self.pe_dim + 2*self.n_outputs, self.pe_dim + 2*self.n_outputs)).to(self.device)
        P[self.pe_dim:self.pe_dim+self.n_outputs, self.pe_dim:self.pe_dim+self.n_outputs] = -self.M
        P[self.pe_dim + self.n_outputs:, self.pe_dim:self.pe_dim + self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
        
        # Initialize projection matrix P
        # P_2 = 
        # P_2[self.pe_dim:self.pe_dim+self.n_outputs, self.pe_dim:self.pe_dim+self.n_outputs] = -self.M
        # P_2[self.pe_dim + self.n_outputs:, self.pe_dim:self.pe_dim + self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
        

        # Prepare context and query data
        context_pe = pe_features[torch.arange(batch_size).unsqueeze(-1), context_indices]
        context_labels = labels.gather(-1, context_indices)
        query_pe = pe_features[torch.arange(batch_size).unsqueeze(-1), query_indices]
        
        # Prepare inputs
        context_z = self._prepare_inputs(context_pe, context_labels)
        query_z = self._prepare_inputs(query_pe)
        
        # Concatenate for full processing
        full_z = torch.cat([context_z, query_z], dim=1).transpose(1, 2)
        context_z = context_z.transpose(1, 2)
        
        # Initialize predictions
        current_h = torch.ones([batch_size, n_samples, self.n_outputs]).to(self.device) / self.n_categories
        
        # Apply multiple layers of attention
        for layer_idx in range(self.n_layers):
            # Apply self-attention
            attention_output = self.attention_layer(full_z, context_z, P, valid_mask)
            full_z = attention_output + full_z
            context_z = context_z + attention_output[:, :, :context_z.size(2)]

            import pdb
            # pdb.set_trace()

            # # Apply cross-attention
            if self.use_ct:
                cross_attention_output = self.cross_attention(self.embedding_matrix, full_z, self.embedding_matrix)
                full_z = cross_attention_output + full_z
                context_z = context_z + cross_attention_output[:, :, :context_z.size(2)]

            if self.use_ff:
                ff_output = self.feedforward(full_z[:, -2 * self.n_outputs:, :], layer_idx)
                # ff_output = ff_output.transpose(1, 2)
                full_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] = full_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] + ff_output
                context_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] = context_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :]  + ff_output[:, :, :context_z.size(2)]
            
        
        # Extract final predictions
        predictions = full_z[:, -self.n_outputs:, :]
        return predictions

    # def ff_layer(self, ff_input, layer_idx):
    #     """Apply feedforward layer"""
    def feedforward(self, h, layer):
        # from shape (batch_size, 2 * emb_size, n + 1) to (batch_size, n + 1, 2 * emb_size)
        h_out = h.permute(0, 2, 1)
        for ff_layer in range(self.num_ff_layers):
            # import pdb
            # pdb.set_trace()
            h_out = self.ff_weights[layer][ff_layer](h_out)
            h_out = F.gelu(h_out)

        h_out = self.ff_weights[layer][-1](h_out)

        # from shape (batch_size, n + 1, hidden_size) to (batch_size, emb_size, n + 1)
        return h_out.permute(0, 2, 1)


    def train_step_ignore_contain8(self, pe_features, labels, labeled_indices, context_indices, query_indices, valid_type = 0, ignore_classes=[15, 5, 6, 7],valid_classes=[34,4,8,13,14,16,49,52]):
        """
        Training step with cross attention and class ignoring
        """
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        

        
        # Get predictions with cross attention
        out = self.forward(labeled_pe_features, labels, context_indices, query_indices)
        
        # # Convert to probabilities
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        # predicted_logits = torch.softmax(softmax_input.squeeze(-1), dim=1).float()
        

        if (valid_type==0):
            valid_classes=[15, 5, 6, 7,34,4,8,13,14,16,49,52]
        elif (valid_type==1):
            valid_classes=[34,4,8,13,14,16,49,52]
        elif (valid_type==2):
            valid_classes=list(range(0,118))

        # Create a mask for valid classes
        valid_classes_mask = torch.zeros(self.n_categories, dtype=torch.bool, device=self.device)
        valid_classes_mask[valid_classes] = True
        
        # Create a copy of softmax_input and zero out scores for invalid classes
        masked_softmax_input = softmax_input.clone()
        masked_softmax_input[:, ~valid_classes_mask] = float('-inf')  # Set to -inf so they become 0 after softmax
        
        # Apply softmax only on valid classes
        predicted_logits = F.softmax(masked_softmax_input.squeeze(-1), dim=1).float()
    

        
        # Split predictions
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get labels
        context_labels = labels.gather(-1, context_indices)
        query_labels = labels.gather(-1, query_indices)
        
        # Reshape for loss
        context_pred = context_pred.permute(0, 2, 1)
        query_pred = query_pred.permute(0, 2, 1)
        context_pred = context_pred.reshape(-1, self.n_categories)
        query_pred = query_pred.reshape(-1, self.n_categories)
        context_labels = context_labels.reshape(-1)
        query_labels = query_labels.reshape(-1)


        valid_classes=[34,4,8,13,14,16,49,52]
        # import pdb
        # pdb.set_trace()
        # import pdb
        # pdb.set_trace()
        # Create masks for valid classes
        context_valid_mask = torch.tensor([t in valid_classes for t in context_labels], 
                                        device=context_labels.device)
        query_valid_mask = torch.tensor([t in valid_classes for t in query_labels], 
                                        device=query_labels.device)

        # # Create masks for valid classes
        # context_valid_mask = ~torch.tensor([t in valid_classes for t in context_labels], 
        #                                 device=context_labels.device)
        # query_valid_mask = ~torch.tensor([t in valid_classes for t in query_labels], 
        #                                 device=query_labels.device)

        # Filter predictions and labels for loss computation
        context_pred_filtered = context_pred[context_valid_mask]
        context_labels_filtered = context_labels[context_valid_mask]
        query_pred_filtered = query_pred[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        # import pdb
        # pdb.set_trace()
        # Compute losses only on valid classes
        criterion = nn.CrossEntropyLoss()
        context_loss = criterion(context_pred_filtered, context_labels_filtered) if len(context_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        query_loss = criterion(query_pred_filtered, query_labels_filtered) if len(query_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        
        # Weight losses by valid samples
        valid_context_size = context_valid_mask.sum()
        valid_query_size = query_valid_mask.sum()
        valid_total = valid_context_size + valid_query_size
        
        if valid_total > 0:
            # print('icl_query_pred',query_pred_filtered)
            # print('query_pred_filtered',query_pred_filtered)
            # print('query_labels_filtered',query_labels_filtered)
            # print('context_pred_filtered',context_pred_filtered)
            # print('context_labels_filtered',context_labels_filtered)
            total_loss = (valid_context_size / valid_total) * context_loss + (valid_query_size / valid_total) * query_loss
        else:
            total_loss = torch.tensor(0.0, device=self.device)
        
        # Compute accuracy only on valid classes
        pred_categories = query_pred.argmax(dim=-1)
        query_pred_filtered = pred_categories[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        import pdb
        # pdb.set_trace()
        if len(query_pred_filtered) > 0:
            query_accuracy = (query_pred_filtered == query_labels_filtered).float().mean()
            valid = 1
        else:
            query_accuracy = torch.tensor(0.0, device=self.device)
            valid = 0
        # Reshape predictions for return value
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels, valid

    def train_step_ignore(self, pe_features, labels, labeled_indices, context_indices, query_indices, ignore_classes=[15, 5, 6, 7]):
        """
        Training step with cross attention and class ignoring
        """
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        
        # Get predictions with cross attention
        out = self.forward(labeled_pe_features, labels, context_indices, query_indices)
        
        # Convert to probabilities
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        predicted_logits = torch.softmax(softmax_input.squeeze(-1), dim=1).float()
        
        # Split predictions
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get labels
        context_labels = labels.gather(-1, context_indices)
        query_labels = labels.gather(-1, query_indices)
        
        # Reshape for loss
        context_pred = context_pred.permute(0, 2, 1)
        query_pred = query_pred.permute(0, 2, 1)
        context_pred = context_pred.reshape(-1, self.n_categories)
        query_pred = query_pred.reshape(-1, self.n_categories)
        context_labels = context_labels.reshape(-1)
        query_labels = query_labels.reshape(-1)
        
        # Create masks for valid classes
        context_valid_mask = ~torch.tensor([t in ignore_classes for t in context_labels], 
                                        device=context_labels.device)
        query_valid_mask = ~torch.tensor([t in ignore_classes for t in query_labels], 
                                        device=query_labels.device)
        
        # Filter predictions and labels for loss computation
        context_pred_filtered = context_pred[context_valid_mask]
        context_labels_filtered = context_labels[context_valid_mask]
        query_pred_filtered = query_pred[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        
        # Compute losses only on valid classes
        criterion = nn.CrossEntropyLoss()
        context_loss = criterion(context_pred_filtered, context_labels_filtered) if len(context_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        query_loss = criterion(query_pred_filtered, query_labels_filtered) if len(query_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        
        # Weight losses by valid samples
        valid_context_size = context_valid_mask.sum()
        valid_query_size = query_valid_mask.sum()
        valid_total = valid_context_size + valid_query_size
        
        if valid_total > 0:
            total_loss = (valid_context_size / valid_total) * context_loss + (valid_query_size / valid_total) * query_loss
        else:
            total_loss = torch.tensor(0.0, device=self.device)
        
        # Compute accuracy only on valid classes
        pred_categories = query_pred.argmax(dim=-1)
        query_pred_filtered = pred_categories[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        
        if len(query_pred_filtered) > 0:
            query_accuracy = (query_pred_filtered == query_labels_filtered).float().mean()
            valid = 1
        else:
            query_accuracy = torch.tensor(0.0, device=self.device)
            valid = 0
        # Reshape predictions for return value
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels, valid

    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices, valid_mask=None):
        """Training step with cross attention"""
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        labels_after = labels.gather(-1, labeled_indices)
        # Get predictions
        out = self.forward(labeled_pe_features, labels_after, context_indices, query_indices)
        
        # Convert to probabilities
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        predicted_logits = torch.softmax(softmax_input.squeeze(-1), dim=1).float()
        
        # Split predictions
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get labels
        context_labels = labels_after.gather(-1, context_indices)
        query_labels = labels_after.gather(-1, query_indices)
        
        # Reshape for loss
        context_pred = context_pred.permute(0, 2, 1)
        query_pred = query_pred.permute(0, 2, 1)
        context_pred = context_pred.reshape(-1, self.n_categories)
        query_pred = query_pred.reshape(-1, self.n_categories)
        context_labels = context_labels.reshape(-1)
        query_labels = query_labels.reshape(-1)
        
        # Compute losses
        criterion = nn.CrossEntropyLoss()
        context_loss = criterion(context_pred, context_labels)
        query_loss = criterion(query_pred, query_labels)
        total_loss = context_size / n_labeled * context_loss + query_size / n_labeled * query_loss
        
        # Compute accuracy
        pred_categories = query_pred.argmax(dim=-1)
        query_accuracy = (pred_categories == query_labels).float().mean()
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels




class InContextClassifier_Ori_Reset_Layers(nn.Module):
    def __init__(self, n_layers=2, n_categories=2, kernel='linear', pe_dim=4, use_ff=False, n_outputs=5,heads=1,use_ct=False,ff_hidden_size=10,num_ff_layers=2,shared_weights=False,one_hot_em=False,init_seed=0):
        super().__init__()
        # Basic settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cuda")
        self.n_layers = n_layers
        self.pe_dim = pe_dim
        self.n_categories = n_categories
        self.n_outputs = n_categories
        self.kernel = kernel
        # self.kernel ='rbf'
        self.use_ff = use_ff
        self.heads = heads
        self.use_ct  = use_ct

        gen = torch.Generator().manual_seed(init_seed)

        # Initialize transformation matrices for self attention
        self.W_Q = torch.zeros((heads,pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        self.W_K = torch.zeros((heads,pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        self.W_V = torch.zeros((heads,pe_dim + 2*self.n_outputs, pe_dim + 2*self.n_outputs)).to(self.device)
        self.W_O = torch.zeros((pe_dim + 2*self.n_outputs),heads * (pe_dim + 2*self.n_outputs)).to(self.device)
        
        # Initialize query and key matrices for cross-attention (from TransformerGDInterleaved)
        self.W_Q_cross = torch.zeros((heads, pe_dim + 2 * self.n_outputs, pe_dim + 2 * self.n_outputs)).to(self.device)
        self.W_K_cross = torch.zeros((heads, pe_dim + 2 * self.n_outputs, self.n_outputs)).to(self.device)
        self.W_V_cross = torch.zeros((heads, pe_dim + 2 * self.n_outputs, self.n_outputs)).to(self.device)
        self.W_O_cross = torch.zeros((pe_dim + 2*self.n_outputs),heads * (pe_dim + 2*self.n_outputs)).to(self.device)
        
        # self.W_O
        # nn.init.kaiming_normal_(self.W_O, mode='fan_in', nonlinearity='relu')
        for head in range(heads):
            # Identity matrices for feature transformations (self attention)
            self.W_Q[head,:pe_dim, :pe_dim] = torch.eye(pe_dim).to(self.device)
            self.W_K[head,:pe_dim, :pe_dim] = torch.eye(pe_dim).to(self.device)
            # self.W_V[head,pe_dim:pe_dim+self.n_outputs, pe_dim:pe_dim+self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
            # W_O
            self.W_O[:,head * (pe_dim + 2*self.n_outputs):(head+1) * (pe_dim + 2*self.n_outputs)] = torch.eye((pe_dim + 2*self.n_outputs)).to(self.device)

            # Set up cross attention components like in TransformerGDInterleaved
            self.W_Q_cross[head, -self.n_outputs:, -self.n_outputs:] = torch.eye(self.n_outputs).to(self.device)
            self.W_K_cross[head, -self.n_outputs:] = torch.eye(self.n_outputs).to(self.device)
            self.W_V_cross[head, pe_dim:-self.n_outputs] = torch.eye(self.n_outputs).to(self.device)

            self.W_O_cross[:,head * (pe_dim + 2*self.n_outputs):(head+1) * (pe_dim + 2*self.n_outputs)] = torch.eye((pe_dim + 2*self.n_outputs)).to(self.device)
        
        
        # Initialize learnable parameters
        self.M = nn.Parameter(torch.randn(self.n_outputs, self.n_outputs).to(self.device) * 0.1, requires_grad=True)
        self.alpha = nn.Parameter(torch.randn((self.n_layers, self.n_outputs), generator=gen).to(self.device), requires_grad=True)
        self.kernel_param = nn.Parameter(torch.ones(1).to(self.device),requires_grad=True)
        self.embedding_matrix = nn.Parameter(
            torch.randn((self.n_outputs, self.n_categories), generator=gen).to(self.device),requires_grad=True)
        
        self.P_2 = torch.eye(self.pe_dim + 2*self.n_outputs).to(self.device)
        # Initialize initial embedding matrix
        if (one_hot_em==True):
            self.embedding_matrix = nn.Parameter(
                torch.eye(self.n_outputs, n_categories).to(self.device),
                requires_grad=False
            )
        else:
            self.embedding_matrix = nn.Parameter(torch.randn(self.n_outputs, n_categories).to(self.device))

        # Initialize feedforward layers
        # if self.use_ff:
        #     self.ff_layers = nn.ModuleList([
        #         nn.ModuleList([
        #             nn.Linear(self.n_outputs, self.n_outputs, bias=False),
        #             nn.Linear(self.n_outputs, self.n_outputs, bias=False)
        #         ]) for _ in range(self.n_layers)
        #     ])
        # use_ff = use_ff
        # use_ff = 
        
        self.ff_hidden_size = ff_hidden_size
        self.num_ff_layers = num_ff_layers
        # Initialize FF weights
        ff_weight_list = []
        self.shared_weights = shared_weights
        # import pdb
        # pdb.set_trace()
        for ff_layer in range(self.n_layers):
            if (shared_weights and ff_layer>=1):
                # import pdb
                # pdb.set_trace()
                # input layer
                # layer_list = [nn.Linear(2 * self.n_outputs, self.ff_hidden_size, bias=True)]

                # # hidden layers
                # for _ in range(self.num_ff_layers - 1):
                #     layer_list.append(nn.Linear(self.ff_hidden_size, self.ff_hidden_size, bias=True))

                # # output layer
                # layer_list.append(nn.Linear(self.ff_hidden_size,  self.n_outputs, bias=True))

                ff_weight_list.append(nn.ModuleList(layer_list))
            else:
                # input layer
                layer_list = [nn.Linear(2 * self.n_outputs, self.ff_hidden_size, bias=True)]

                # hidden layers
                for _ in range(self.num_ff_layers - 1):
                    layer_list.append(nn.Linear(self.ff_hidden_size, self.ff_hidden_size, bias=True))

                # output layer
                layer_list.append(nn.Linear(self.ff_hidden_size,  self.n_outputs, bias=True))

                ff_weight_list.append(nn.ModuleList(layer_list))

        self.ff_weights = nn.ModuleList(ff_weight_list)

    def _encode_labels(self, labels):
        """Encode labels into one-hot vectors"""
        encoded = F.one_hot(labels, num_classes=self.n_categories).to(self.device)
        return encoded

    def get_attention_scores(self, Q, K, valid_mask=None):

        # for head in n_heads:
        """Compute attention scores with optional valid mask"""
        if self.kernel == 'linear':
            scores = self.kernel_param * torch.einsum('bdi,bdj->bij', Q, K)
        elif self.kernel == 'rbf':
            diff = Q.unsqueeze(-1) - K.unsqueeze(-2)
            sqdist = torch.sum(diff ** 2, dim=1)
            scores = torch.exp(-sqdist / (2 * self.kernel_param ** 2))
        elif self.kernel == 'exp':
            scores = torch.einsum('bdi,bdj->bij', Q, K)
        else:  # default to scaled dot-product
            scores = torch.einsum('bdi,bdj->bij', Q, K)
            scores = scores / math.sqrt(Q.size(1))
        if valid_mask is not None:
            attention_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
            scores = scores.masked_fill(~attention_mask, float('-inf'))
        
        if self.kernel == 'softmax':
            scores = F.softmax(scores, dim=-1)
        if self.kernel == 'exp':
            return torch.exp(scores / self.kernel_param)
        return scores

    def cross_attention(self, key, query,value):
        """Cross attention mechanism from TransformerGDInterleaved"""
        # Transform inputs
        heads_output = []
        for h in range(self.heads):
            import pdb
            # pdb.set_trace()
            Q = torch.einsum("hid,bdm->bhim", self.W_Q_cross[h].unsqueeze(0), query)

            K = torch.einsum("hid,dn->hin", self.W_K_cross[h].unsqueeze(0), key)
            V = torch.einsum("hid,dn->hin", self.W_V_cross[h].unsqueeze(0), value)
            
            # Compute attention scores
            scores = torch.einsum('bhim,hin->bhmn', Q, K)
            scores = F.softmax(scores, dim=-1)

            # Apply attention
            attn = torch.einsum("hin,bhmn->bhim", V, scores)

            # # Apply projection (simplified from original)
            # P = torch.eye(query.size(1)).to(self.device)
            # P[self.pe_dim + self.n_outputs:-self.n_outputs, 
            #   self.pe_dim + self.n_outputs:-self.n_outputs] = self.M
            
            output = torch.einsum("ji,bhim->bjm", self.P_2, attn)
            heads_output.append(output)
        # Concatenate heads and apply layer-specific output projection
        multi_head_output = torch.cat(heads_output, dim=1)
        import pdb
        # pdb.set_trace()
        output = torch.matmul(self.W_O_cross.unsqueeze(0), multi_head_output)
        return output

    def attention_layer(self, query_encoded, context_encoded, P, valid_mask,layer_idx):
        """GDPP self-attention mechanism"""
        n_context = context_encoded.shape[-2]
        heads_output = []
        for h in range(self.heads):
            # Self attention
            import pdb
            # pdb.set_trace()
            Q = torch.matmul(self.W_Q[h], query_encoded)
            K = torch.matmul(self.W_K[h], context_encoded)
            # torch.matmul(query_encoded,self.W_Q[layer_idx][h])
            self.W_V_1 =  self.W_V.clone().detach()
            # print(self.W_Q[h].shape)
            for head in range(self.heads):
                pe_dim = self.pe_dim
                self.W_V_1[head,pe_dim:pe_dim+self.n_outputs, pe_dim:pe_dim+self.n_outputs] =  torch.diag_embed(self.alpha[layer_idx]).to(self.device)
            attention_weights = self.get_attention_scores(Q, K, valid_mask)
            V = torch.matmul(self.W_V_1[h], context_encoded)
            
            attention_weights = attention_weights.unsqueeze(2)
            context = V.unsqueeze(1) * attention_weights
            if self.kernel != 'softmax':
                context = context * 1 / n_context
            context = torch.sum(context, dim=-1)
            context = context.permute(0, 2, 1)
            # Apply self attention result
            head_context = torch.matmul(P, context)
            heads_output.append(head_context)

        # Concatenate heads and apply layer-specific output projection
        multi_head_output = torch.cat(heads_output, dim=1)
        # import pdb
        # pdb.set_trace()
        output = torch.matmul(self.W_O, multi_head_output)
        # torch.matmul(multi_head_output, self.W_O)
        import pdb
        # pdb.set_trace()
        # output = multi_head_output
        return output
    def _prepare_inputs(self, pe_features, labels=None):
        """Prepare inputs for attention"""
        batch_size = pe_features.shape[0]
        n_samples = pe_features.shape[1]
        

        if labels is None:
            one_hot_yi = torch.zeros(batch_size, n_samples, self.n_categories).to(self.device)
            centered_yi = one_hot_yi - (1 / self.n_categories)
        else:
            encoded = self._encode_labels(labels)
            centered_yi = encoded - 1 / self.n_categories

        encoded_vectors = torch.cat([
            pe_features,
            torch.matmul(self.embedding_matrix, centered_yi.transpose(1, 2)).transpose(1, 2),
            torch.zeros(batch_size, n_samples, self.n_outputs).to(self.device)
        ], dim=2)
        # nvn
        return encoded_vectors

    def forward(self, pe_features, labels=None, context_indices=None, query_indices=None, valid_mask=None):
        """Forward pass implementing GDPP logic with cross attention"""
        # print('self.embedding_matrix',self.embedding_matrix)
        
        if labels is None or context_indices is None:
            return torch.ones(len(pe_features), self.n_outputs).to(self.device) / self.n_categories

        batch_size = pe_features.shape[0]
        n_samples = pe_features.shape[1]
        
        # Initialize projection matrix P
        P = torch.zeros((self.pe_dim + 2*self.n_outputs, self.pe_dim + 2*self.n_outputs)).to(self.device)
        P[self.pe_dim:self.pe_dim+self.n_outputs, self.pe_dim:self.pe_dim+self.n_outputs] = -self.M
        P[self.pe_dim + self.n_outputs:, self.pe_dim:self.pe_dim + self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
        
        # Initialize projection matrix P
        # P_2 = 
        # P_2[self.pe_dim:self.pe_dim+self.n_outputs, self.pe_dim:self.pe_dim+self.n_outputs] = -self.M
        # P_2[self.pe_dim + self.n_outputs:, self.pe_dim:self.pe_dim + self.n_outputs] = torch.eye(self.n_outputs).to(self.device)
        

        # Prepare context and query data
        context_pe = pe_features[torch.arange(batch_size).unsqueeze(-1), context_indices]
        context_labels = labels.gather(-1, context_indices)
        query_pe = pe_features[torch.arange(batch_size).unsqueeze(-1), query_indices]
        
        # Prepare inputs
        context_z = self._prepare_inputs(context_pe, context_labels)
        query_z = self._prepare_inputs(query_pe)
        
        # Concatenate for full processing
        full_z = torch.cat([context_z, query_z], dim=1).transpose(1, 2)
        context_z = context_z.transpose(1, 2)
        
        # Initialize predictions
        current_h = torch.ones([batch_size, n_samples, self.n_outputs]).to(self.device) / self.n_categories
        
        # Apply multiple layers of attention
        for layer_idx in range(self.n_layers):
            # Apply self-attention
            attention_output = self.attention_layer(full_z, context_z, P, valid_mask,layer_idx)
            full_z = attention_output + full_z
            context_z = context_z + attention_output[:, :, :context_z.size(2)]

            # if layer_idx>=1:
            # print(full_z[0])
            # # Apply cross-attention
            if self.use_ct:
                cross_attention_output = self.cross_attention(self.embedding_matrix, full_z, self.embedding_matrix)
                full_z = cross_attention_output + full_z
                context_z = context_z + cross_attention_output[:, :, :context_z.size(2)]

            if self.use_ff:
                ff_output = self.feedforward(full_z[:, -2 * self.n_outputs:, :], layer_idx)
                # ff_output = ff_output.transpose(1, 2)
                full_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] = full_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] + ff_output
                context_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :] = context_z[:, -2 * self.n_outputs:-1 * self.n_outputs, :]  + ff_output[:, :, :context_z.size(2)]
            
        
        # Extract final predictions
        predictions = full_z[:, -self.n_outputs:, :]
        return predictions

    # def ff_layer(self, ff_input, layer_idx):
    #     """Apply feedforward layer"""
    def feedforward(self, h, layer):
        # from shape (batch_size, 2 * emb_size, n + 1) to (batch_size, n + 1, 2 * emb_size)
        h_out = h.permute(0, 2, 1)
        for ff_layer in range(self.num_ff_layers):
            # import pdb
            # pdb.set_trace()
            h_out = self.ff_weights[layer][ff_layer](h_out)
            # print(h_out.shape)
            h_out = F.gelu(h_out)
            # print(h_out.shape)

        h_out = self.ff_weights[layer][-1](h_out)

        # from shape (batch_size, n + 1, hidden_size) to (batch_size, emb_size, n + 1)
        return h_out.permute(0, 2, 1)


    def train_step_ignore_contain8(self, pe_features, labels, labeled_indices, context_indices, query_indices, valid_type = 0, ignore_classes=[15, 5, 6, 7],valid_classes=[34,4,8,13,14,16,49,52]):
        """
        Training step with cross attention and class ignoring
        """
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        

        
        # Get predictions with cross attention
        out = self.forward(labeled_pe_features, labels, context_indices, query_indices)
        
        # # Convert to probabilities
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        # predicted_logits = torch.softmax(softmax_input.squeeze(-1), dim=1).float()
        

        if (valid_type==0):
            valid_classes=[15, 5, 6, 7,34,4,8,13,14,16,49,52]
        elif (valid_type==1):
            valid_classes=[34,4,8,13,14,16,49,52]
        elif (valid_type==2):
            valid_classes=list(range(0,118))

        # Create a mask for valid classes
        valid_classes_mask = torch.zeros(self.n_categories, dtype=torch.bool, device=self.device)
        valid_classes_mask[valid_classes] = True
        
        # Create a copy of softmax_input and zero out scores for invalid classes
        masked_softmax_input = softmax_input.clone()
        masked_softmax_input[:, ~valid_classes_mask] = float('-inf')  # Set to -inf so they become 0 after softmax
        
        # Apply softmax only on valid classes
        predicted_logits = F.softmax(masked_softmax_input.squeeze(-1), dim=1).float()
    

        
        # Split predictions
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get labels
        context_labels = labels.gather(-1, context_indices)
        query_labels = labels.gather(-1, query_indices)
        
        # Reshape for loss
        context_pred = context_pred.permute(0, 2, 1)
        query_pred = query_pred.permute(0, 2, 1)
        context_pred = context_pred.reshape(-1, self.n_categories)
        query_pred = query_pred.reshape(-1, self.n_categories)
        context_labels = context_labels.reshape(-1)
        query_labels = query_labels.reshape(-1)


        valid_classes=[34,4,8,13,14,16,49,52]
        # import pdb
        # pdb.set_trace()
        # import pdb
        # pdb.set_trace()
        # Create masks for valid classes
        context_valid_mask = torch.tensor([t in valid_classes for t in context_labels], 
                                        device=context_labels.device)
        query_valid_mask = torch.tensor([t in valid_classes for t in query_labels], 
                                        device=query_labels.device)

        # # Create masks for valid classes
        # context_valid_mask = ~torch.tensor([t in valid_classes for t in context_labels], 
        #                                 device=context_labels.device)
        # query_valid_mask = ~torch.tensor([t in valid_classes for t in query_labels], 
        #                                 device=query_labels.device)

        # Filter predictions and labels for loss computation
        context_pred_filtered = context_pred[context_valid_mask]
        context_labels_filtered = context_labels[context_valid_mask]
        query_pred_filtered = query_pred[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        # import pdb
        # pdb.set_trace()
        # Compute losses only on valid classes
        criterion = nn.CrossEntropyLoss()
        context_loss = criterion(context_pred_filtered, context_labels_filtered) if len(context_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        query_loss = criterion(query_pred_filtered, query_labels_filtered) if len(query_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        
        # Weight losses by valid samples
        valid_context_size = context_valid_mask.sum()
        valid_query_size = query_valid_mask.sum()
        valid_total = valid_context_size + valid_query_size
        
        if valid_total > 0:
            # print('icl_query_pred',query_pred_filtered)
            # print('query_pred_filtered',query_pred_filtered)
            # print('query_labels_filtered',query_labels_filtered)
            # print('context_pred_filtered',context_pred_filtered)
            # print('context_labels_filtered',context_labels_filtered)
            total_loss = (valid_context_size / valid_total) * context_loss + (valid_query_size / valid_total) * query_loss
        else:
            total_loss = torch.tensor(0.0, device=self.device)
        
        # Compute accuracy only on valid classes
        pred_categories = query_pred.argmax(dim=-1)
        query_pred_filtered = pred_categories[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        import pdb
        # pdb.set_trace()
        if len(query_pred_filtered) > 0:
            query_accuracy = (query_pred_filtered == query_labels_filtered).float().mean()
            valid = 1
        else:
            query_accuracy = torch.tensor(0.0, device=self.device)
            valid = 0
        # Reshape predictions for return value
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels, valid

    def train_step_ignore(self, pe_features, labels, labeled_indices, context_indices, query_indices, ignore_classes=[15, 5, 6, 7]):
        """
        Training step with cross attention and class ignoring
        """
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        
        # Get predictions with cross attention
        out = self.forward(labeled_pe_features, labels, context_indices, query_indices)
        
        # Convert to probabilities
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        predicted_logits = torch.softmax(softmax_input.squeeze(-1), dim=1).float()
        
        # Split predictions
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get labels
        context_labels = labels.gather(-1, context_indices)
        query_labels = labels.gather(-1, query_indices)
        
        # Reshape for loss
        context_pred = context_pred.permute(0, 2, 1)
        query_pred = query_pred.permute(0, 2, 1)
        context_pred = context_pred.reshape(-1, self.n_categories)
        query_pred = query_pred.reshape(-1, self.n_categories)
        context_labels = context_labels.reshape(-1)
        query_labels = query_labels.reshape(-1)
        
        # Create masks for valid classes
        context_valid_mask = ~torch.tensor([t in ignore_classes for t in context_labels], 
                                        device=context_labels.device)
        query_valid_mask = ~torch.tensor([t in ignore_classes for t in query_labels], 
                                        device=query_labels.device)
        
        # Filter predictions and labels for loss computation
        context_pred_filtered = context_pred[context_valid_mask]
        context_labels_filtered = context_labels[context_valid_mask]
        query_pred_filtered = query_pred[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        
        # Compute losses only on valid classes
        criterion = nn.CrossEntropyLoss()
        context_loss = criterion(context_pred_filtered, context_labels_filtered) if len(context_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        query_loss = criterion(query_pred_filtered, query_labels_filtered) if len(query_pred_filtered) > 0 else torch.tensor(0.0, device=self.device)
        
        # Weight losses by valid samples
        valid_context_size = context_valid_mask.sum()
        valid_query_size = query_valid_mask.sum()
        valid_total = valid_context_size + valid_query_size
        
        if valid_total > 0:
            total_loss = (valid_context_size / valid_total) * context_loss + (valid_query_size / valid_total) * query_loss
        else:
            total_loss = torch.tensor(0.0, device=self.device)
        
        # Compute accuracy only on valid classes
        pred_categories = query_pred.argmax(dim=-1)
        query_pred_filtered = pred_categories[query_valid_mask]
        query_labels_filtered = query_labels[query_valid_mask]
        
        if len(query_pred_filtered) > 0:
            query_accuracy = (query_pred_filtered == query_labels_filtered).float().mean()
            valid = 1
        else:
            query_accuracy = torch.tensor(0.0, device=self.device)
            valid = 0
        # Reshape predictions for return value
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels, valid

    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices, valid_mask=None):
        """Training step with cross attention"""
        pe_features = pe_features.to(self.device)
        labels = labels.to(self.device).long()
        
        batch_size, n_samples, _ = pe_features.shape
        n_labeled = labeled_indices.shape[-1]
        context_size = context_indices.shape[-1]
        query_size = query_indices.shape[-1]
        
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        labels_after = labels.gather(-1, labeled_indices)
        # Get predictions
        out = self.forward(labeled_pe_features, labels_after, context_indices, query_indices)
        
        # Convert to probabilities
        softmax_input = torch.matmul(self.embedding_matrix.T, out)
        predicted_logits = torch.softmax(softmax_input.squeeze(-1), dim=1).float()
        
        # Split predictions
        context_pred = predicted_logits[:, :, :context_size]
        query_pred = predicted_logits[:, :, context_size:]
        
        # Get labels
        context_labels = labels_after.gather(-1, context_indices)
        query_labels = labels_after.gather(-1, query_indices)
        
        # Reshape for loss
        context_pred = context_pred.permute(0, 2, 1)
        query_pred = query_pred.permute(0, 2, 1)
        context_pred = context_pred.reshape(-1, self.n_categories)
        query_pred = query_pred.reshape(-1, self.n_categories)
        context_labels = context_labels.reshape(-1)
        query_labels = query_labels.reshape(-1)
        
        # Compute losses
        criterion = nn.CrossEntropyLoss()
        context_loss = criterion(context_pred, context_labels)
        query_loss = criterion(query_pred, query_labels)
        total_loss = context_size / n_labeled * context_loss + query_size / n_labeled * query_loss
        
        # Compute accuracy
        pred_categories = query_pred.argmax(dim=-1)
        query_accuracy = (pred_categories == query_labels).float().mean()
        query_pred_labels = pred_categories.reshape(batch_size, query_size)
        # print(pred_categories.unique())
        # print(context_labels.unique())
        # print(query_labels.unique())
        # Count occurrences of each value in pred_categories
        pred_counts = torch.bincount(pred_categories.flatten())
        # print(f"pred_categories counts: 0s = {pred_counts[0].item()}, 1s = {pred_counts[1].item()}")

        # Count occurrences of each value in query_labels
        query_counts = torch.bincount(query_labels.flatten())
        # print(f"query_labels counts: 0s = {query_counts[0].item()}, 1s = {query_counts[1].item()}")

        # Calculate accuracy by class
        correct_0 = ((pred_categories == 0) & (query_labels == 0)).sum().item()
        correct_1 = ((pred_categories == 1) & (query_labels == 1)).sum().item()
        total_0 = (query_labels == 0).sum().item()
        total_1 = (query_labels == 1).sum().item()

        # print(f"Class 0 accuracy: {correct_0}/{total_0} = {correct_0/total_0:.4f}")
        # print(f"Class 1 accuracy: {correct_1}/{total_1} = {correct_1/total_1:.4f}")

        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels

    def load_pretrained_first_layer(self, checkpoint_path, map_location=None):
        """
        加载单层(layer=1)预训练模型到多层模型中，只将单层的alpha参数应用到第一层，
        其他层保持随机初始化
        
        参数:
            checkpoint_path: 预训练单层模型的路径
            map_location: 设备映射（如果需要在不同设备间加载）
        
        返回:
            self: 加载了预训练参数的当前模型
        """
        # 加载预训练模型的状态字典
        if map_location is None:
            pretrained_state_dict = torch.load(checkpoint_path)
        else:
            pretrained_state_dict = torch.load(checkpoint_path, map_location=map_location)
        
        # 获取当前模型的状态字典
        current_state_dict = self.state_dict()
        
        # 创建新的状态字典，初始使用当前模型的随机初始化值
        new_state_dict = current_state_dict.copy()
        
        # import pdb
        # pdb.set_trace()
        # 复制所有非层特定参数
        pretrained_state_dict = pretrained_state_dict.state_dict()
        for key, value in pretrained_state_dict.items():
            if key == 'alpha':
                # 只处理alpha参数的第一层
                pretrained_alpha = value
                if pretrained_alpha.shape[0] > 1:
                    pretrained_alpha = pretrained_alpha[0:1]  # 只取第一层
                
                # 保留当前多层模型的alpha值
                current_alpha = current_state_dict['alpha']
                
                # 只替换第一层的alpha，其他层保持随机初始化
                new_alpha = current_alpha.clone()
                new_alpha[0] = pretrained_alpha[0]  # 复制第一层的alpha
                new_state_dict['alpha'] = new_alpha
                print(f"已加载第一层alpha参数，其他层保持随机初始化")
                
            elif key.startswith('ff_weights.'):
                # 只复制第一层的FF权重
                layer_index = int(key.split('.')[1])
                if layer_index == 0:
                    new_state_dict[key] = value
                    print(f"已加载FF参数: {key}")
                # 其他层的FF权重保持随机初始化
            elif key in ['embedding_matrix', 'kernel_param', 'M']:
                # 直接复制这些可学习参数
                new_state_dict[key] = value
                print(f"已加载参数: {key}, 形状: {value.shape}")
            elif key in ['W_Q', 'W_K', 'W_V', 'W_O', 'W_Q_cross', 'W_K_cross', 'W_V_cross', 'W_O_cross']:
                # 复制注意力机制相关参数
                new_state_dict[key] = value
                print(f"已加载参数: {key}, 形状: {value.shape}")
            else:
                # 直接复制其他参数
                new_state_dict[key] = value
        
        # 加载新的状态字典
        self.load_state_dict(new_state_dict)
        
        print(f"成功将单层模型加载到{self.n_layers}层模型中，只有第一层的alpha和FF参数来自预训练模型")
        return self