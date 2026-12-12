import pytest

from jaxforge.exceptions import JaxForgeIntentError
from jaxforge.prompts.intent import IntentClassifier


class TestIntentClassifier:
    def test_classify_build(self):
        assert IntentClassifier.classify("build a model") == "build"
        assert IntentClassifier.classify("create an mlp") == "build"

    def test_classify_train(self):
        assert IntentClassifier.classify("train the model on data") == "train"
        assert IntentClassifier.classify("fit the model") == "train"

    def test_classify_evaluate(self):
        assert IntentClassifier.classify("evaluate the accuracy") == "evaluate"
        assert IntentClassifier.classify("test on test set") == "evaluate"

    def test_classify_save_and_load(self):
        assert IntentClassifier.classify("save it") == "save"
        assert IntentClassifier.classify("load checkpoint") == "load"

    def test_classify_data_pipeline(self):
        assert IntentClassifier.classify("load data from memory") == "load_data"
        assert (
            IntentClassifier.classify("preprocess the dataset by standardizing")
            == "preprocess_data"
        )
        assert IntentClassifier.classify("analyze data to find mean") == "analyze_data"
        assert IntentClassifier.classify("plot the training curve") == "visualize_data"
        assert IntentClassifier.classify("visualize the dataset distribution") == "visualize_data"

    def test_avoids_substring_collisions_and_rejects_unknown(self):
        # 'overfitting' contains 'fit', 'latest' contains 'test', 'state' contains 'stat'
        assert IntentClassifier.classify("train model to prevent overfitting") == "train"
        assert IntentClassifier.classify("evaluate latest model state") == "evaluate"

        with pytest.raises(JaxForgeIntentError):
            IntentClassifier.classify("")
        with pytest.raises(JaxForgeIntentError):
            IntentClassifier.classify("hello there")

    def test_realistic_ml_prompts_avoid_false_data_or_viz_classification(self):
        assert (
            IntentClassifier.classify("Train my CNN on the MNIST dataset for 10 epochs") == "train"
        )
        assert IntentClassifier.classify("Evaluate my model on the test dataset") == "evaluate"
        assert IntentClassifier.classify("Build a classifier for a tabular dataset") == "build"
        assert (
            IntentClassifier.classify("Build a graph neural network for node classification")
            == "build"
        )
        assert IntentClassifier.classify("Train my model and validate every epoch") == "train"
        assert IntentClassifier.classify("Build a model with 80/20 split") == "build"
