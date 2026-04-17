# coding=utf-8
import re
import numpy as np
from collections import defaultdict
from lime.lime_text import LimeTextExplainer

class SentimentModel:
    def __init__(self, model_type="CNN"):
        self.model_type = model_type
        self.positive_words = {
            'good', 'great', 'excellent', 'wonderful', 'amazing', 'fantastic',
            'love', 'happy', 'joy', 'delight', 'pleasure', 'satisfied',
            'best', 'better', 'perfect', 'awesome', 'incredible', 'superb',
            'enjoy', 'fun', 'exciting', 'brilliant', 'outstanding', 'remarkable',
            'beautiful', 'nice', 'pleasant', 'positive', 'optimistic', 'hopeful'
        }
        self.negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'poor', 'worst',
            'hate', 'sad', 'angry', 'frustrated', 'disappointed', 'unhappy',
            'worse', 'awful', 'disgusting', 'boring', 'dull', 'annoying',
            'problem', 'issue', 'difficult', 'hard', 'negative', 'pessimistic',
            'ugly', 'nasty', 'unpleasant', 'terrifying', 'scary', 'fearful'
        }
        
        self.model_weights = {
            'CNN': {'pos_bias': 0.3, 'neg_bias': 0.4, 'context_weight': 0.2},
            'LSTM': {'pos_bias': 0.25, 'neg_bias': 0.35, 'context_weight': 0.35},
            'BiLSTM': {'pos_bias': 0.35, 'neg_bias': 0.3, 'context_weight': 0.4},
            'GRU': {'pos_bias': 0.2, 'neg_bias': 0.45, 'context_weight': 0.25},
            'BiGRU': {'pos_bias': 0.3, 'neg_bias': 0.3, 'context_weight': 0.5},
            'CNN_LSTM': {'pos_bias': 0.28, 'neg_bias': 0.38, 'context_weight': 0.32}
        }
    
    def tokenize(self, text):
        text = text.lower()
        text = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", text)
        tokens = text.split()
        return tokens
    
    def calculate_sentiment_score(self, text):
        tokens = self.tokenize(text)
        weights = self.model_weights.get(self.model_type, self.model_weights['CNN'])
        
        pos_score = 0.0
        neg_score = 0.0
        word_importance = {}
        
        for i, token in enumerate(tokens):
            importance = 1.0
            
            context_window = 2
            for j in range(max(0, i - context_window), min(len(tokens), i + context_window + 1)):
                if j != i:
                    neighbor = tokens[j]
                    if neighbor in self.positive_words or neighbor in self.negative_words:
                        importance += weights['context_weight'] * 0.1
            
            if token in self.positive_words:
                base_score = weights['pos_bias'] * importance
                pos_score += base_score
                word_importance[token] = {
                    'score': base_score,
                    'sentiment': 'positive',
                    'position': i
                }
            elif token in self.negative_words:
                base_score = weights['neg_bias'] * importance
                neg_score += base_score
                word_importance[token] = {
                    'score': -base_score,
                    'sentiment': 'negative',
                    'position': i
                }
            else:
                word_importance[token] = {
                    'score': 0.0,
                    'sentiment': 'neutral',
                    'position': i
                }
        
        total_score = pos_score - neg_score
        
        if total_score > 0.5:
            sentiment = 'positive'
            confidence = min(0.95, 0.5 + total_score * 0.3)
        elif total_score < -0.3:
            sentiment = 'negative'
            confidence = min(0.95, 0.5 + abs(total_score) * 0.3)
        else:
            sentiment = 'neutral'
            confidence = 0.5 + abs(total_score) * 0.2
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'pos_score': pos_score,
            'neg_score': neg_score,
            'word_importance': word_importance,
            'tokens': tokens
        }
    
    def predict_proba(self, texts):
        results = []
        for text in texts:
            analysis = self.calculate_sentiment_score(text)
            
            if analysis['sentiment'] == 'positive':
                pos_prob = analysis['confidence']
                neg_prob = 1 - pos_prob
            elif analysis['sentiment'] == 'negative':
                neg_prob = analysis['confidence']
                pos_prob = 1 - neg_prob
            else:
                pos_prob = 0.5
                neg_prob = 0.5
            
            results.append([neg_prob, pos_prob])
        
        return np.array(results)

class ModelExplainer:
    def __init__(self):
        self.available_models = ['CNN', 'LSTM', 'BiLSTM', 'GRU', 'BiGRU', 'CNN_LSTM']
        self.models = {}
        self.lime_explainer = LimeTextExplainer(
            class_names=['negative', 'positive'],
            random_state=42
        )
        
        for model_name in self.available_models:
            self.models[model_name] = SentimentModel(model_type=model_name)
    
    def get_available_models(self):
        return self.available_models
    
    def normalize_scores(self, word_importance, tokens):
        scores = [word_importance.get(token, {}).get('score', 0.0) for token in tokens]
        
        if not scores:
            return {token: 0.0 for token in tokens}
        
        max_abs = max(abs(s) for s in scores)
        if max_abs == 0:
            return {token: 0.0 for token in tokens}
        
        normalized = {}
        for token, score in zip(tokens, scores):
            normalized[token] = score / max_abs
        
        return normalized
    
    def get_color_for_score(self, score):
        if score > 0.3:
            return 'rgba(34, 197, 94, {})'.format(min(0.8, 0.3 + abs(score) * 0.5))
        elif score < -0.3:
            return 'rgba(239, 68, 68, {})'.format(min(0.8, 0.3 + abs(score) * 0.5))
        elif score > 0:
            return 'rgba(34, 197, 94, {})'.format(0.1 + abs(score) * 0.3)
        elif score < 0:
            return 'rgba(239, 68, 68, {})'.format(0.1 + abs(score) * 0.3)
        else:
            return 'rgba(156, 163, 175, 0.1)'
    
    def explain_text(self, text, model_name='CNN'):
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available models: {self.available_models}")
        
        model = self.models[model_name]
        
        analysis = model.calculate_sentiment_score(text)
        
        try:
            exp = self.lime_explainer.explain_instance(
                text,
                model.predict_proba,
                num_features=10,
                num_samples=100
            )
            
            lime_importance = dict(exp.as_list())
        except Exception as e:
            lime_importance = {}
        
        normalized_scores = self.normalize_scores(analysis['word_importance'], analysis['tokens'])
        
        highlighted_tokens = []
        for token in analysis['tokens']:
            lime_score = lime_importance.get(token, 0.0)
            model_score = normalized_scores.get(token, 0.0)
            
            combined_score = (lime_score + model_score) / 2 if lime_score != 0 else model_score
            
            highlighted_tokens.append({
                'token': token,
                'score': float(combined_score),
                'model_score': float(model_score),
                'lime_score': float(lime_score),
                'color': self.get_color_for_score(combined_score),
                'sentiment': analysis['word_importance'].get(token, {}).get('sentiment', 'neutral')
            })
        
        proba = model.predict_proba([text])[0]
        
        return {
            'model': model_name,
            'text': text,
            'tokens': analysis['tokens'],
            'highlighted_tokens': highlighted_tokens,
            'prediction': {
                'sentiment': analysis['sentiment'],
                'confidence': float(analysis['confidence']),
                'probabilities': {
                    'negative': float(proba[0]),
                    'positive': float(proba[1])
                }
            },
            'word_importance': [
                {
                    'token': token,
                    'score': float(normalized_scores.get(token, 0.0)),
                    'lime_score': float(lime_importance.get(token, 0.0))
                }
                for token in analysis['tokens']
                if abs(normalized_scores.get(token, 0.0)) > 0.01 or abs(lime_importance.get(token, 0.0)) > 0.01
            ],
            'top_positive': [
                {'token': t, 'score': float(normalized_scores.get(t, 0.0))}
                for t in analysis['tokens']
                if normalized_scores.get(t, 0.0) > 0.2
            ][:5],
            'top_negative': [
                {'token': t, 'score': float(normalized_scores.get(t, 0.0))}
                for t in analysis['tokens']
                if normalized_scores.get(t, 0.0) < -0.2
            ][:5]
        }
    
    def compare_models(self, text, model_names):
        results = []
        
        for model_name in model_names:
            if model_name in self.models:
                explanation = self.explain_text(text, model_name)
                results.append(explanation)
        
        return {
            'text': text,
            'models_compared': model_names,
            'results': results,
            'comparison_summary': self._generate_comparison_summary(results)
        }
    
    def _generate_comparison_summary(self, results):
        if not results:
            return {}
        
        predictions = {}
        for result in results:
            model = result['model']
            predictions[model] = {
                'sentiment': result['prediction']['sentiment'],
                'confidence': result['prediction']['confidence']
            }
        
        all_tokens = set()
        for result in results:
            for token_info in result['word_importance']:
                all_tokens.add(token_info['token'])
        
        token_comparison = {}
        for token in all_tokens:
            token_comparison[token] = {}
            for result in results:
                for token_info in result['word_importance']:
                    if token_info['token'] == token:
                        token_comparison[token][result['model']] = token_info['score']
                        break
        
        agreements = {
            'sentiment': len(set(p['sentiment'] for p in predictions.values())) == 1,
            'top_words': []
        }
        
        return {
            'predictions': predictions,
            'token_comparison': token_comparison,
            'agreements': agreements
        }
