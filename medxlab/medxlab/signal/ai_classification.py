"""
AI-based signal classification with robust error handling.
"""

import numpy as np
import warnings

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    warnings.warn("scikit-learn not installed. AI classification features will be limited.", ImportWarning)


class SignalPreprocessor:
    """
    Preprocessor for signal data before classification.
    """
    
    def __init__(self, normalize=True):
        """
        Initialize the preprocessor.
        
        Parameters:
        -----------
        normalize : bool, optional
            Whether to normalize features. Default is True
        """
        self.normalize = normalize
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE and normalize else None
        self.fitted = False
    
    def extract_features(self, signal):
        """
        Extract statistical features from signal.
        
        Parameters:
        -----------
        signal : array_like
            Input signal(s). Can be 1-D or 2-D (samples x features)
            
        Returns:
        --------
        ndarray
            Feature matrix
        """
        signal = np.asarray(signal)
        
        if signal.size == 0:
            raise ValueError("Input signal is empty")
        
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Handle single signal
        if signal.ndim == 1:
            signal = signal.reshape(1, -1)
        
        features = []
        for s in signal:
            # Statistical features
            feat = [
                np.mean(s),
                np.std(s),
                np.max(s),
                np.min(s),
                np.median(s),
                np.percentile(s, 25),
                np.percentile(s, 75),
                np.sum(s ** 2),  # Energy
                np.sum(np.diff(s) ** 2),  # Activity
                np.sum(np.abs(np.diff(s))),  # Mobility
            ]
            features.append(feat)
        
        return np.array(features)
    
    def fit_transform(self, X):
        """
        Fit preprocessor and transform data.
        
        Parameters:
        -----------
        X : array_like
            Input features
            
        Returns:
        --------
        ndarray
            Transformed features
        """
        X = np.asarray(X)
        
        if X.size == 0:
            raise ValueError("Input is empty")
        
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.normalize and self.scaler is not None:
            X_transformed = self.scaler.fit_transform(X)
            self.fitted = True
            return X_transformed
        return X
    
    def transform(self, X):
        """
        Transform data using fitted preprocessor.
        
        Parameters:
        -----------
        X : array_like
            Input features
            
        Returns:
        --------
        ndarray
            Transformed features
        """
        X = np.asarray(X)
        
        if X.size == 0:
            raise ValueError("Input is empty")
        
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.normalize and self.scaler is not None:
            if not self.fitted:
                raise RuntimeError("Preprocessor must be fitted before transform")
            return self.scaler.transform(X)
        return X


class SignalClassifier:
    """
    Signal classifier using machine learning.
    """
    
    def __init__(self, model_type='random_forest', n_estimators=100):
        """
        Initialize the classifier.
        
        Parameters:
        -----------
        model_type : str, optional
            Type of model to use. Default is 'random_forest'
        n_estimators : int, optional
            Number of estimators for ensemble methods. Default is 100
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for SignalClassifier. Install with: pip install scikit-learn")
        
        self.model_type = model_type
        self.n_estimators = n_estimators
        self.model = None
        self.preprocessor = SignalPreprocessor()
        self.is_trained = False
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the classifier.
        
        Parameters:
        -----------
        X_train : array_like
            Training features (n_samples x n_features)
        y_train : array_like
            Training labels (n_samples,)
            
        Raises:
        -------
        ValueError
            If inputs are invalid
        """
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)
        
        if X_train.size == 0:
            raise ValueError("X_train is empty")
        
        if y_train.size == 0:
            raise ValueError("y_train is empty")
        
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(
                f"Number of samples in X ({X_train.shape[0]}) and y ({y_train.shape[0]}) must match"
            )
        
        # Handle NaN values
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Preprocess and train
        X_processed = self.preprocessor.fit_transform(X_train)
        self.model.fit(X_processed, y_train)
        self.is_trained = True
    
    def predict(self, X_test):
        """
        Make predictions.
        
        Parameters:
        -----------
        X_test : array_like
            Test features (n_samples x n_features)
            
        Returns:
        --------
        ndarray
            Predicted labels
            
        Raises:
        -------
        RuntimeError
            If model hasn't been trained
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        X_test = np.asarray(X_test)
        
        if X_test.size == 0:
            raise ValueError("X_test is empty")
        
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        X_processed = self.preprocessor.transform(X_test)
        
        return self.model.predict(X_processed)
    
    def predict_proba(self, X_test):
        """
        Get prediction probabilities.
        
        Parameters:
        -----------
        X_test : array_like
            Test features (n_samples x n_features)
            
        Returns:
        --------
        ndarray
            Class probabilities
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        X_test = np.asarray(X_test)
        
        if X_test.size == 0:
            raise ValueError("X_test is empty")
        
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        X_processed = self.preprocessor.transform(X_test)
        
        return self.model.predict_proba(X_processed)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance.
        
        Parameters:
        -----------
        X_test : array_like
            Test features
        y_test : array_like
            True labels
            
        Returns:
        --------
        dict
            Dictionary with accuracy and classification report
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before evaluation")
        
        X_test = np.asarray(X_test)
        y_test = np.asarray(y_test)
        
        if X_test.shape[0] != y_test.shape[0]:
            raise ValueError("Number of samples in X and y must match")
        
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'predictions': predictions
        }
