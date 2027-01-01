import streamlit as st
import torch
import numpy as np
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

from model import DigitCNN


# 1. Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)


# 2. Select device
device = torch.device("cpu")


# 3. Load trained model
@st.cache_resource
def load_model():

    model = DigitCNN().to(device)

    model.load_state_dict(
        torch.load(
            "models/digit_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


# 4. Preprocess the user's drawing
def preprocess_image(image_array):

    image = Image.fromarray(
        image_array.astype("uint8")
    ).convert("RGB")

    # Convert to grayscale
    image = image.convert("L")

    # Invert colors to match MNIST
    image = ImageOps.invert(image)

    # Remove faint background pixels
    image = image.point(
        lambda pixel: 255 if pixel > 40 else 0
    )

    # Find digit boundaries
    bbox = image.getbbox()

    if bbox is None:
        return None

    image = image.crop(bbox)

    # Resize while maintaining aspect ratio
    image.thumbnail((20, 20))

    # Place digit in 28 x 28 image
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Convert image to NumPy array
    image_array = np.array(
        canvas,
        dtype=np.float32
    ) / 255.0

    # Convert to PyTorch tensor
    tensor = torch.tensor(
        image_array
    ).unsqueeze(0).unsqueeze(0)

    # Normalize like MNIST
    tensor = (tensor - 0.1307) / 0.3081

    return tensor.to(device)


# 5. Main application interface
st.title("🔢 Handwritten Digit Recognition")

st.write(
    "Draw any digit between 0 and 9 "
    "and let our Deep Learning model recognise it."
)

st.info(
    "Draw one large digit in the centre of the canvas."
)

# 6. Drawing canvas
st.subheader("Draw Your Digit")

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=15,
    stroke_color="#000000",
    background_color="#FFFFFF",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="digit_canvas",
    return_image_data=True
)

if st.button("Clear Canvas"):
    st.rerun()

# 7. Prediction button
if st.button("Predict Digit", type="primary"):

    if canvas_result.image_data is None:

        st.warning("Please draw a digit first.")

    else:

        input_tensor = preprocess_image(
            canvas_result.image_data
        )

        if input_tensor is None:

            st.warning(
                "No digit detected. Please draw again."
            )

        else:

            # Display processed image
            st.subheader("Processed Image (28 × 28)")

            processed_image = (
                input_tensor.squeeze().cpu().numpy()
            )

            st.image(
                processed_image,
                caption="Image given to the CNN model",
                width=150,
                clamp=True
            )
            
            model = load_model()

            with torch.no_grad():

                outputs = model(input_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )

                confidence, predicted = torch.max(
                    probabilities,
                    dim=1
                )

            digit = predicted.item()
            score = confidence.item() * 100

            st.success(
                f"Predicted Digit: {digit}"
            )

            st.metric(
                "Prediction Confidence",
                f"{score:.2f}%"
            )

            # Show probability scores
            st.subheader("Prediction Probabilities")

            probability_values = (
                probabilities[0].cpu().numpy()
            )

            st.bar_chart(
                {
                    "Probability": probability_values
                }
            )

            st.caption(
                "Confidence is the model's predicted "
                "probability, not a guarantee of correctness."
            )


# 8. Footer
st.divider()

st.caption(
    "Developed using Python, PyTorch and CNN | "
    "MNIST Handwritten Digit Recognition Project"
)
