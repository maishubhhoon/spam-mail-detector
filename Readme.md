# Spam Mail Detector #

## Introduction

This project was completed as part of the QSkill AI & Machine Learning Internship. The aim of this project is to identify whether a message is spam or not spam (ham) using Machine Learning and Natural Language Processing (NLP) techniques.

## Project Objective

The objective of this project is to build a model that can automatically classify text messages as spam or ham based on their content.

## Dataset

The SMS Spam Collection dataset was used for this project. The dataset contains thousands of SMS messages that are already labeled as either spam or ham.

## Tools and Libraries Used

* Python
* Pandas
* NumPy
* Scikit-learn

## Project Workflow

1. Loaded the SMS Spam Collection dataset.
2. Preprocessed and organized the message data.
3. Converted text messages into numerical features using TF-IDF Vectorization.
4. Split the dataset into training and testing sets.
5. Trained a Multinomial Naive Bayes classifier.
6. Evaluated the model using accuracy score, confusion matrix, and classification report.
7. Tested the model with custom messages entered by the user.

## Results

The model achieved an accuracy of approximately 97.9% on the test dataset.

Confusion Matrix:

[[966, 0],
[23, 126]]

The model was able to correctly classify most spam and non-spam messages with high accuracy.

## Sample Testing

Example 1:

Input:
"claim your lottery now"

Output:
SPAM

Example 2:

Input:
"congratulation, you have been selected for AI/ML internship at QSkill "

Output:
NOT SPAM

## Learning Outcomes

Through this project, I learned:

* Text preprocessing techniques
* Feature extraction using TF-IDF
* Basics of Natural Language Processing
* Machine Learning classification
* Model evaluation using performance metrics

## Conclusion

The Spam Mail Detector successfully classified SMS messages with high accuracy. This project helped me understand how machine learning can be applied to real-world text classification problems.

## Author

Shubham Dhoke

QSkill 

AI & Machine Learning Internship (June 2026)
