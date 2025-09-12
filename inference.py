from deepface import DeepFace

# Compare using Facenet
result_facenet = DeepFace.verify(
    "monteirolobato.jpg", "adv_face.jpg",
    model_name="Facenet",
    enforce_detection=False,
    detector_backend="mtcnn"
)
print("Facenet:", result_facenet)

# Compare using ArcFace
result_arcface = DeepFace.verify(
    "monteirolobato.jpg", "adv_face.jpg",
    model_name="ArcFace",
    enforce_detection=False,
    detector_backend="mtcnn"
)
print("ArcFace:", result_arcface)

# Compare using VGG-Face
result_vgg = DeepFace.verify(
    "monteirolobato.jpg", "adv_face.jpg",
    model_name="VGG-Face",
    enforce_detection=False,
    detector_backend="mtcnn"
)
print("VGG-Face:", result_vgg)

