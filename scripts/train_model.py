from sklearn.neighbors import KNeighborsClassifier
from sklearn import svm


def train_knn(X_train, y_train):

    knn = KNeighborsClassifier(n_neighbors=5)

    knn.fit(X_train, y_train)

    return knn



def train_svm(X_train, y_train):

    svm_model = svm.SVC(kernel='linear', probability=True)

    svm_model.fit(X_train, y_train)

    return svm_model