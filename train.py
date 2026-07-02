import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms

# -------------------------------------------------------
# My device configuration
# -------------------------------------------------------
# I'd rather be safe and check for CUDA availability
my_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------------------------------------
# Hyperparameters and such
# -------------------------------------------------------
my_num_epochs = 100
my_learning_rate = 1e-4
my_beta = 0.00025  # KL divergence weight (beta-VAE style)

# Sometimes I want gradient accumulation if I have memory constraints
my_accum_steps = 1  
# We'll define a batch size. The "effective" batch size can be bigger than 'my_batch_size'.
my_batch_size = 4
my_eff_batch_size = my_batch_size * my_accum_steps

# -------------------------------------------------------
# Data loading
# -------------------------------------------------------
# I'm resizing images, converting them to tensor, and normalizing them
my_transform = transforms.Compose([
    transforms.Resize((56, 56)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# I'm pulling images from an ImageFolder structure
my_dataset = torchvision.datasets.ImageFolder(
    root='./data/train',
    transform=my_transform
)

# The data loader: combine samples into mini-batches
my_dataloader = torch.utils.data.DataLoader(
    my_dataset,
    batch_size=my_batch_size,
    shuffle=True
)

# -------------------------------------------------------
# Model setup
# -------------------------------------------------------
# I'm assuming you have a definition for `VAE()` somewhere above or imported.
# Or rename it to "MyVAE()" if you want a custom class name.
model = VAE().to(my_device)

# We'll use Adam because it's a popular choice
my_optimizer = optim.Adam(model.parameters(), lr=my_learning_rate)

# Just to keep track of losses over epochs
all_train_losses = []

# -------------------------------------------------------
# Training loop
# -------------------------------------------------------
for epoch_idx in range(my_num_epochs):
    # Put the model in training mode (important for batchnorm/dropout, etc.)
    model.train()

    epoch_loss = 0.0

    # Iterate over the entire dataset
    for i, (images, _) in enumerate(my_dataloader):
        # push images to GPU if available
        images = images.to(my_device)

        # ---------------------------------------------------
        # Forward pass
        # ---------------------------------------------------
        # The model should return reconstructed images and the encoded stats
        reconst, encoded = model(images)

        # MSE-based reconstruction loss
        recon_loss = nn.MSELoss()(reconst, images)

        # For the VAE's KL term:
        # We chunk the encoded stats into mean & logvar along the channel dimension
        mu, logvar = torch.chunk(encoded, 2, dim=1)

        # Using the standard VAE KL formula
        kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        # Weighted sum of reconstruction + KL
        loss = recon_loss + my_beta * kl_divergence

        # ---------------------------------------------------
        # Gradient accumulation
        # ---------------------------------------------------
        # If I'm splitting my batch into smaller chunks to fit in memory,
        # I need to divide the loss accordingly so that after accumulating
        # gradients for 'my_accum_steps' times, the overall gradient is correct.
        loss = loss / my_accum_steps

        # Backpropagate
        loss.backward()

        # Only update weights after 'my_accum_steps' mini-batches
        if (i + 1) % my_accum_steps == 0:
            my_optimizer.step()
            my_optimizer.zero_grad()

        # Add the (un-divided) loss back for logging
        epoch_loss += loss.item() * my_accum_steps

        # ---------------------------------------------------
        # Print progress
        # ---------------------------------------------------
        print(f'Epoch [{epoch_idx+1}/{my_num_epochs}], Step [{i+1}/{len(my_dataloader)}], '
              f'Loss: {loss.item() * my_accum_steps:.4f}, '
              f'Recon: {recon_loss.item():.4f}, KL: {kl_divergence.item():.4f}')

        # ---------------------------------------------------
        # Quick sample & save
        # ---------------------------------------------------
        # I'll do a quick reconstruction check on the first image in the batch
        with torch.no_grad():
            sample_image = images[0].unsqueeze(0)              # shape: (1, 3, 56, 56)
            sample_reconst = model(sample_image)[0]            # model output is (reconst, enc) -> we want reconst

            # Undo the normalization for viewing
            sample_image = (sample_image * 0.5) + 0.5
            sample_reconst = (sample_reconst * 0.5) + 0.5

            # Save the reconstructed image
            torchvision.utils.save_image(sample_reconst, 'my_reconstructed.png')

    # At the end of the epoch, I'll record the average epoch loss
    all_train_losses.append(epoch_loss / len(my_dataloader))

    # Optionally save model checkpoint every epoch
    torch.save(model.state_dict(), f'my_vae_model_epoch_{epoch_idx+1}.pth')

print('Training finished, model saved!')

