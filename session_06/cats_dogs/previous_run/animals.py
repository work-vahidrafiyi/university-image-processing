# ============================================================
# مرحله ۱ ـ دانلود مجموعه‌داده و بررسی پوشه‌های گربه و سگ
# ============================================================

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

# ثابت کردن بذر برای اینکه تقسیم تصاویر در اجراهای مختلف یکسان باشد
SEED = 42
tf.keras.utils.set_random_seed(SEED)

# دانلود مجموعه‌داده؛ در اجرای بعدی، Keras از فایل دانلودشده استفاده می‌کند
url = "https://storage.googleapis.com/tensorflow-1-public/course2/cats_and_dogs_filtered.zip"
zip_path = Path(tf.keras.utils.get_file("cats_and_dogs_filtered.zip", origin=url))

# فایل فشرده شامل دو پوشه است و داخل هرکدام، عکس‌های گربه و سگ جدا هستند
with ZipFile(zip_path) as archive:
    archive.extractall(zip_path.parent)

data_dir = zip_path.parent / "cats_and_dogs_filtered"
development_dir = data_dir / "train"
test_dir = data_dir / "validation"

# ترتیب کلاس‌ها مهم است: گربه برچسب صفر و سگ برچسب یک می‌گیرد
folder_names = ["cats", "dogs"]
class_names = ["Cat", "Dog"]

for folder in folder_names:
    n_development = len(list((development_dir / folder).glob("*.jpg")))
    n_test = len(list((test_dir / folder).glob("*.jpg")))
    print(f"{folder} | تصاویر آموزش و اعتبارسنجی: {n_development} | تصاویر آزمون: {n_test}")


# ============================================================
# مرحله ۲ ـ تنظیم نحوهٔ خواندن تصاویر رنگی با Keras
# ============================================================

# هر تصویر رنگی سه کانال قرمز، سبز و آبی دارد
# همهٔ تصاویر به ارتفاع و عرض یکسان تبدیل می‌شوند تا بتوان آن‌ها را در یک دسته قرار داد
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

image_options = {
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "color_mode": "rgb",
    "label_mode": "binary",
    "class_names": folder_names,
}


# ============================================================
# مرحله ۳ و ۴ ـ تغییر اندازه و تقسیم تصاویر به آموزش، اعتبارسنجی و آزمون
# ============================================================

# Keras هنگام خواندن هر تصویر، آن را به اندازهٔ ۱۲۸×۱۲۸ تبدیل می‌کند
# از ۲۰۰۰ تصویر پوشه train، تعداد ۱۶۰۰ برای آموزش و ۴۰۰ برای اعتبارسنجی است
train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
    development_dir,
    validation_split=0.2,
    subset="both",
    seed=SEED,
    shuffle=True,
    **image_options,
)

# این پوشهٔ جداگانه ۱۰۰۰ تصویر دارد و فقط بعد از آموزش برای آزمون استفاده می‌شود
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    shuffle=False,
    **image_options,
)

# مشاهدهٔ شکل یک دسته: تعداد تصویر، ارتفاع، عرض، تعداد کانال
for images, labels in train_ds.take(1):
    print("شکل یک دسته تصویر:", images.shape)
    print("شکل برچسب‌های همان دسته:", labels.shape)

# نمایش سه تصویر آموزشی از هر کلاس همراه با برچسب واقعی
fig, axes = plt.subplots(2, 3, figsize=(8, 5))

for label, folder in enumerate(folder_names):
    # مسیرهای متعلق به اعتبارسنجی در فهرست تصاویر آموزشی وجود ندارند
    examples = [p for p in train_ds.file_paths if Path(p).parent.name == folder][:3]

    for ax, path in zip(axes[label], examples):
        image = tf.keras.utils.load_img(path, target_size=IMAGE_SIZE)
        ax.imshow(image)
        ax.set_title(f"True: {class_names[label]}")
        ax.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# مرحله ۵ ـ ساخت شبکهٔ CNN مطابق معماری فایل درس
# ============================================================

model = tf.keras.Sequential([
    # ورودی: تصویر رنگی با ۱۲۸ سطر، ۱۲۸ ستون و ۳ کانال
    layers.Input(shape=(128, 128, 3)),

    # شدت پیکسل‌ها از بازهٔ ۰ تا ۲۵۵ به بازهٔ ۰ تا ۱ تبدیل می‌شود
    # چون این لایه داخل مدل است، روی تصاویر آموزش و آزمون یکسان عمل می‌کند
    layers.Rescaling(1.0 / 255),

    # بخش اول: استخراج ویژگی‌های محلی مثل لبه‌ها با ۳۲ فیلتر
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # بخش دوم: ترکیب ویژگی‌های قبلی با ۶۴ فیلتر
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # بخش سوم: یادگیری الگوهای پیچیده‌تر با ۱۲۸ فیلتر
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # تبدیل نقشه‌های ویژگی به یک بردار و ترکیب ویژگی‌ها برای تصمیم‌گیری
    layers.Flatten(),
    layers.Dense(128, activation="relu"),

    # هنگام آموزش، بخشی از خروجی‌های لایهٔ قبلی تصادفی صفر می‌شوند
    layers.Dropout(0.5),

    # خروجی یک عدد بین صفر و یک است: احتمال تخمینی کلاس سگ
    layers.Dense(1, activation="sigmoid"),
])

# نمایش شکل خروجی هر لایه و تعداد پارامترهای شبکه
model.summary()


# ============================================================
# مرحله ۶ ـ آموزش مدل و رسم روند یادگیری
# ============================================================

# چون مسئله دو کلاس دارد و خروجی مدل یک عدد است، از خطای دودویی استفاده می‌کنیم
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# در هر دوره، مدل با تصاویر آموزشی یاد می‌گیرد
# در پایان دوره، عملکردش روی تصاویر اعتبارسنجی هم اندازه‌گیری می‌شود
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    verbose=2,
)

# نمودار سمت چپ دقت و نمودار سمت راست مقدار خطا را نشان می‌دهد
epochs = range(1, len(history.history["loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, metric in zip(axes, ["accuracy", "loss"]):
    ax.plot(epochs, history.history[metric], "o-", label="Training")
    ax.plot(epochs, history.history["val_" + metric], "s-", label="Validation")
    ax.set(xlabel="Epoch", ylabel=metric.capitalize(), xticks=list(epochs))
    ax.legend()
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()


# ============================================================
# مرحله ۷ ـ محاسبهٔ دقت اعتبارسنجی و دقت آزمون نهایی
# ============================================================

# آخرین دقت اعتبارسنجی در تاریخچهٔ آموزش ذخیره شده است
val_accuracy = history.history["val_accuracy"][-1]

# اکنون مدل را روی تمام تصاویر کنارگذاشته‌شدهٔ آزمون ارزیابی می‌کنیم
test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)

print(f"Validation Accuracy: {val_accuracy:.2%}")
print(f"Test Accuracy:       {test_accuracy:.2%}")
print(f"Test Loss:           {test_loss:.4f}")


# ============================================================
# مرحله ۸ ـ انتخاب چند تصویر جدید و پیش‌بینی کلاس آن‌ها
# ============================================================

# از مجموعهٔ آزمون سه گربه و سه سگ انتخاب می‌کنیم
# این تصاویر در آموزش یا اعتبارسنجی استفاده نشده‌اند
rng = np.random.default_rng(SEED)
sample_paths = []
true_labels = []

for label, folder in enumerate(folder_names):
    paths = sorted((test_dir / folder).glob("*.jpg"))
    chosen_indices = rng.choice(len(paths), size=3, replace=False)

    for index in chosen_indices:
        sample_paths.append(paths[index])
        true_labels.append(label)

# تصاویر انتخابی را با همان ابعاد و ترتیب کانال‌های ورودی مدل آماده می‌کنیم
sample_images = []
for path in sample_paths:
    image = tf.keras.utils.load_img(path, target_size=IMAGE_SIZE, color_mode="rgb",
                                    interpolation="bilinear")
    sample_images.append(tf.keras.utils.img_to_array(image))

# شش تصویر را کنار هم قرار می‌دهیم تا مدل هر شش پیش‌بینی را یکجا انجام دهد
# نرمال‌سازی داخل مدل انجام می‌شود، پس اینجا فقط آرایه می‌سازیم
sample_batch = np.stack(sample_images)
dog_probabilities = model.predict(sample_batch, verbose=0).ravel()

# اگر احتمال سگ بودن حداقل ۰٫۵ باشد، کلاس سگ (۱) انتخاب می‌شود
# در غیر این صورت، کلاس گربه (۰) انتخاب می‌شود
predicted_labels = (dog_probabilities >= 0.5).astype(int)


# ============================================================
# مرحله ۹ ـ نمایش تصویر ورودی همراه با کلاس واقعی و تشخیص مدل
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(11, 7))

for i, ax in enumerate(axes.flat):
    actual = true_labels[i]
    predicted = predicted_labels[i]
    p_dog = dog_probabilities[i]

    # عنوان سبز یعنی تشخیص درست و عنوان قرمز یعنی تشخیص اشتباه
    title_color = "green" if actual == predicted else "red"

    ax.imshow(sample_images[i].astype("uint8"))
    ax.set_title(
        f"True: {class_names[actual]} | Pred: {class_names[predicted]}\\n"
        f"P(Dog): {p_dog:.1%}",
        color=title_color,
    )
    ax.axis("off")

plt.tight_layout()
plt.show()