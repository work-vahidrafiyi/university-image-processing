"""اسلاید ۱۱ — طبقه‌بندی ارقام دست‌نویس با SVM خطی.

load_digits با return_X_y=True تصویرهای ۸×۸ را به شکل بردارهای ۶۴ پیکسلی
در X و ارقام واقعی ۰ تا ۹ را در y برمی‌گرداند. train_test_split حدود ۸۰٪
داده را برای آموزش و ۲۰٪ را برای آزمون کنار می‌گذارد. random_state=42
تقسیم را تکرارپذیر می‌کند و stratify=y نسبت ارقام را تقریباً حفظ می‌کند.

SVC با kernel="linear" یک مدل SVM خطی می‌سازد. fit مرزهای تصمیم مدل
را فقط از دادهٔ آموزش یاد می‌گیرد. predict یک رقم برای هر نمونهٔ آزمون
حدس می‌زند. accuracy_score پیش‌بینی‌ها را با برچسب‌های واقعی آزمون
مقایسه می‌کند و print سهم پیش‌بینی‌های درست را به صورت عددی بین صفر و یک
چاپ می‌کند. خروجی این اجرا 0.9777777777777777 بود، یعنی مدل ۳۵۲ تصویر
از ۳۶۰ تصویر آزمون را درست تشخیص داد. اسلاید همین مقدار را به صورت
تقریبی ۹۷٫۸٪ نشان می‌دهد.
"""

from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def main():
    # Load flattened images and their digit labels.
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train on the training set and measure accuracy on the test set.
    model = SVC(kernel="linear")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(accuracy_score(y_test, y_pred))


if __name__ == "__main__":
    main()
