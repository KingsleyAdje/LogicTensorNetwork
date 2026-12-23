import torch
import torch.nn as nn
import torch.optim as optim
import ltn

torch.manual_seed(42)

# ==========================================
# 1. DEFINE CNN PREDICATES USING LTNtorch
# ==========================================
class StreetPredicateCNN(nn.Module):
    """
    2D CNN taking a 3-channel (RGB) 16x16 street image and outputting
    a truth value in.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # Global pool -> (Batch, 16, 1, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # Grounding output strictly in [0, 1]
        )

    def forward(self, img):
        return self.classifier(self.features(img))

# Wrap the PyTorch CNNs as LTN Predicates
R = ltn.Predicate(StreetPredicateCNN())  # Detects Red Light
P = ltn.Predicate(StreetPredicateCNN())  # Detects Pedestrian
S = ltn.Predicate(StreetPredicateCNN())  # Learns Safety (unlabeled!)

# ==========================================
# 2. LTN REAL LOGIC OPERATORS & QUANTIFIER
# ==========================================
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum())              # a + b - (a * b)
Equiv = ltn.Connective(ltn.fuzzy_ops.Equiv(
    ltn.fuzzy_ops.AndProd(),
    ltn.fuzzy_ops.ImpliesReichenbach()
))                                                          # Biconditional (<->)
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f")
SatAgg = ltn.fuzzy_ops.SatAgg()

# ==========================================
# 3. SYNTHETIC 2D STREET IMAGE GENERATOR
# ==========================================
def generate_image_batch(batch_size=64):
    """
    Creates synthetic 16x16 RGB images (Batch, 3, 16, 16) with background noise:
    - Red light: Bright red square in the top-left corner (rows 2:5, cols 2:5)
    - Pedestrian: Bright blue vertical bar in the bottom-right (rows 9:15, cols 10:12)
    """
    images = torch.rand(batch_size, 3, 16, 16) * 0.15
    has_red = torch.rand(batch_size) > 0.5
    has_ped = torch.rand(batch_size) > 0.5

    for i in range(batch_size):
        if has_red[i]:
            images[i, 0, 2:5, 2:5] = 0.95  # Red channel spike
        if has_ped[i]:
            images[i, 2, 9:15, 10:12] = 0.95  # Blue channel spike

    return images, has_red.float(), has_ped.float()

# ==========================================
# 4. PHASE 1: TRAIN & FREEZE TEACHERS (R & P)
# ==========================================
print("Phase 1: Training RedLightNet (R) and PedestrianNet (P) on labeled images...")
opt_teachers = optim.Adam(list(R.parameters()) + list(P.parameters()), lr=0.005)
bce = nn.BCELoss()

for step in range(250):
    imgs, y_red, y_ped = generate_image_batch(64)
    x = ltn.Variable("x", imgs)

    # Access .value to pass raw probability tensors into standard PyTorch BCELoss
    loss_teachers = bce(R(x).value, y_red) + bce(P(x).value, y_ped)

    opt_teachers.zero_grad()
    loss_teachers.backward()
    opt_teachers.step()

# Freeze R and P weights
for param in R.parameters():
    param.requires_grad = False
for param in P.parameters():
    param.requires_grad = False

print("Teachers frozen.\n")

# ==========================================
# 5. PHASE 2: TRAIN SafeNet (S) VIA LTN LOGIC LOSS
# ==========================================
print("Phase 2: Training SafeNet (S) across unlabeled batches using LTN Forall...")
opt_S = optim.Adam(S.parameters(), lr=0.005)

for epoch in range(1, 301):
    # Discard ground-truth labels; S learns purely from the symbolic rule!
    unlabeled_imgs, _, _ = generate_image_batch(64)
    x = ltn.Variable("x", unlabeled_imgs)

    # Symbolic formula: Forall x: NOT(R(x) OR P(x)) <-> S(x)
    formula = Forall(x, Equiv(Not(Or(R(x), P(x))), S(x)))
    sat_level = SatAgg(formula)
    loss_logic = 1.0 - sat_level

    opt_S.zero_grad()
    loss_logic.backward()
    opt_S.step()

    if epoch % 60 == 0:
        print(f"Epoch {epoch:3d} | ForAll Truth: {sat_level.item():.4f} | Semantic Loss: {loss_logic.item():.4f}")

# ==========================================
# 6. PHASE 3: RUN SafeNet SOLO ON NEW IMAGES
# ==========================================
print("\nPhase 3: Evaluating SafeNet (S) solo on 4 test images:")
test_imgs = torch.zeros(4, 3, 16, 16)
test_imgs[1, 0, 2:5, 2:5] = 0.95     # Image 1: Red light only
test_imgs[2, 2, 9:15, 10:12] = 0.95  # Image 2: Pedestrian only
test_imgs[3, 0, 2:5, 2:5] = 0.95     # Image 3: Both Red light + Pedestrian
test_imgs[3, 2, 9:15, 10:12] = 0.95

labels = [
    "Clear road (No R, No P)",
    "Red light only         ",
    "Pedestrian only        ",
    "Red light + Pedestrian "
]

with torch.no_grad():
    x_test = ltn.Variable("x_test", test_imgs)
    s_preds = S(x_test).value  # Only predicate S runs!

for label, pred in zip(labels, s_preds):
    decision = "SAFE (GO)" if pred.item() > 0.5 else "UNSAFE (STOP)"
    print(f"{label} -> S(x) = {pred.item():.4f} [{decision}]")
