# coding=utf-8
import json
import os
import random
from collections import defaultdict

random.seed(42)

MODEL_CATEGORIES = {
    'cnn': ['CNN', 'DeepCNN', 'Highway_CNN', 'CNN_MUI', 'DeepCNN_MUI'],
    'rnn': ['LSTM', 'GRU', 'BiLSTM', 'BiGRU', 'BiLSTM_1', 'Highway_BiLSTM_1'],
    'hybrid': ['CNN_LSTM', 'CNN_BiLSTM', 'CLSTM', 'CNN_BiGRU', 'CBiLSTM', 'CGRU']
}

ALL_MODELS = [
    'CNN', 'DeepCNN', 'Highway_CNN', 'CNN_MUI', 'DeepCNN_MUI',
    'LSTM', 'GRU', 'BiLSTM', 'BiGRU', 'BiLSTM_1', 'Highway_BiLSTM_1',
    'CNN_LSTM', 'CNN_BiLSTM', 'CLSTM', 'CNN_BiGRU', 'CBiLSTM', 'CGRU'
]

FIVE_CLASS_LABELS = ['very negative', 'negative', 'neutral', 'positive', 'very positive']
TWO_CLASS_LABELS = ['negative', 'positive']

SAMPLE_TEXTS = [
    "Effective but too-tepid biopic",
    "If you sometimes like to go to the movies to have fun , Wasabi is a good place to start .",
    "Emerges as something rare , an issue movie that 's so honest and keenly observed that it does n't feel like one .",
    "The film provides some great insight into the neurotic mindset of all comics -- even those who have reached the absolute top of the game .",
    "Offers that rare combination of entertainment and education .",
    "Perhaps no picture ever made has more literally showed that the road to hell is paved with good intentions .",
    "Steers turns in a snappy screenplay that curls at the edges ; it 's so clever you want to hate it .",
    "But he somehow pulls it off .",
    "Take Care of My Cat offers a refreshingly different slice of Asian cinema .",
    "This is a film well worth seeing , talking and singing heads and all .",
    "What really surprises about Wisegirls is its low-key quality and genuine tenderness .",
    "One of the greatest family-oriented , fantasy-adventure movies ever .",
    "Ultimately , it ponders the reasons we need stories so much .",
    "An utterly compelling ` who wrote it ' in which the reputation of the most famous author who ever lived comes into question .",
    "Illuminating if overly talky documentary .",
    "A masterpiece four years in the making .",
    "The movie 's ripe , enrapturing beauty will tempt those willing to probe its inscrutable mysteries .",
    "Offers a breath of the fresh air of true sophistication .",
    "A thoughtful , provocative , insistently humanizing film .",
    "With a cast that includes some of the top actors working in independent film , Lovely & Amazing involves us because it is so incisive , so bleakly amusing about how we go about our lives .",
    "A disturbing and frighteningly evocative assembly of imagery and hypnotic music composed by Philip Glass .",
    "Not for everyone , but for those with whom it will connect , it 's a nice departure from standard moviegoing fare .",
    "Scores a few points for doing what it does with a dedicated and good-hearted professionalism .",
    "Occasionally melodramatic , it 's also extremely effective .",
    "An idealistic love story that brings out the latent 15-year-old romantic in everyone .",
    "However , it lacks grandeur and that epic quality often associated with Stevenson 's tale as well as with earlier Disney efforts .",
    "It helps that Lil Bow Wow ... tones down his pint-sized gangsta act to play someone who resembles a real kid .",
    "Guaranteed to move anyone who ever shook , rattled , or rolled .",
    "A masterful film from a master filmmaker , unique in its deceptive grimness , compelling in its fatalist worldview .",
    "Light , cute and forgettable .",
    "If there 's a way to effectively teach kids about the dangers of drugs , I think it 's in projects like the ( unfortunately R-rated ) Paid .",
    "While it would be easy to give Crush the new title of Two Weddings and a Funeral , it 's a far more thoughtful film than any slice of Hugh Grant whimsy .",
    "Though everything might be literate and smart , it never took off and always seemed static .",
    "Cantet perfectly captures the hotel lobbies , two-lane highways , and roadside cafes that permeate Vincent 's days",
    "Ms. Fulford-Wierzbicki is almost spooky in her sulky , calculating Lolita turn .",
    "Though it is by no means his best work , Laissez-Passer is a distinguished and distinctive effort by a bona-fide master , a fascinating film replete with rewards to be had by all willing to make the effort to reap them .",
    "Like most Bond outings in recent years , some of the stunts are so outlandish that they border on being cartoonlike .",
    "A heavy reliance on CGI technology is beginning to creep into the series .",
    "Newton draws our attention like a magnet , and acts circles around her better known co-star , Mark Wahlberg .",
    "The story loses its bite in a last-minute happy ending that 's even less plausible than the rest of the picture .",
    "Much of the way , though , this is a refreshingly novel ride .",
    "Fuller would surely have called this gutsy and at times exhilarating movie a great yarn .",
    "The film makes a strong case for the importance of the musicians in creating the Motown sound .",
    "Karmen moves like rhythm itself , her lips chanting to the beat , her long , braided hair doing little to wipe away the jeweled beads of sweat .",
    "Gosling provides an amazing performance that dwarfs everything else in the film .",
    "A real movie , about real people , that gives us a rare glimpse into a culture most of us do n't know .",
    "Tender yet lacerating and darkly funny fable .",
    "May be spoofing an easy target -- those old ' 50 's giant creature features -- but ... it acknowledges and celebrates their cheesiness as the reason why people get a kick out of watching them today .",
    "The script 's been recycled from dozens of better movies , the plot is far-fetched and the characters are cartoons .",
    "It 's sad to see a film of such promise go so badly awry .",
    "The movie is a mess , but a strangely compelling one .",
    "For all its technical wizardry , the film never connects emotionally .",
    "An interesting failure that 's still worth seeing for its ambition .",
    "The performances are uniformly excellent , even when the material lets them down .",
    "Visually stunning , but emotionally hollow .",
    "A film that challenges and rewards in equal measure .",
    "Too clever by half , but still entertaining .",
    "The kind of movie that stays with you long after the credits roll .",
    "A bold , unflinching look at a difficult subject .",
    "Despite some fine performances , the film never quite gels .",
    "A triumph of style over substance .",
    "Warm , witty , and utterly charming .",
    "A bleak , uncompromising vision that is not for the faint of heart .",
    "The film 's greatest strength is its refusal to patronize its audience .",
    "A delightful confection that never takes itself too seriously .",
    "Powerful , disturbing , and ultimately redemptive .",
    "The kind of film that makes you think and feel in equal measure .",
    "A stunning achievement that ranks among the year 's best .",
    "Though flawed , it 's never less than fascinating .",
    "A gentle , quiet film that speaks volumes .",
    "The movie hits all the right notes without ever feeling manipulative .",
    "A raw , unflinching portrait of life on the edge .",
    "Beautifully crafted and deeply moving .",
    "The film wears its heart on its sleeve , and that 's part of its charm .",
    "A masterclass in subtle storytelling .",
    "The movie never quite lives up to its intriguing premise .",
    "A bold experiment that only partially succeeds .",
    "The kind of film that lingers in the memory .",
    "Witty , sharp , and unexpectedly touching .",
    "A dark , twisted tale that is not for everyone .",
    "The film 's slow pace is deliberate and ultimately rewarding .",
    "A celebration of the human spirit in all its messy glory .",
    "Though predictable , it 's executed with such charm that you wo n't mind .",
    "A haunting , beautiful meditation on love and loss .",
    "The movie is so relentlessly upbeat that it becomes exhausting .",
    "A quiet masterpiece that deserves to be discovered .",
    "The film 's reach exceeds its grasp , but it 's still worth seeing .",
    "A rollicking good time from start to finish .",
    "The movie is well-intentioned but ultimately unsatisfying .",
    "A stunning visual achievement with a story to match ."
]


def generate_confusion_matrix(num_classes, accuracy_base=0.7):
    matrix = [[0] * num_classes for _ in range(num_classes)]
    
    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                matrix[i][j] = int(random.randint(50, 150) * accuracy_base)
            else:
                confusion_rate = (1 - accuracy_base) / (num_classes - 1)
                matrix[i][j] = int(random.randint(5, 30) * confusion_rate * 5)
    
    return matrix


def generate_error_samples(true_label_idx, pred_label_idx, num_samples, labels, text_offset=0):
    samples = []
    for i in range(num_samples):
        text_idx = (text_offset + i * 7) % len(SAMPLE_TEXTS)
        sample = {
            "id": f"{true_label_idx}_{pred_label_idx}_{i}",
            "text": SAMPLE_TEXTS[text_idx],
            "true_label": labels[true_label_idx],
            "true_label_idx": true_label_idx,
            "pred_label": labels[pred_label_idx],
            "pred_label_idx": pred_label_idx,
            "confidence": round(random.uniform(0.5, 0.9), 2)
        }
        samples.append(sample)
    return samples


def generate_model_data(model_name, task_type='five'):
    if task_type == 'five':
        labels = FIVE_CLASS_LABELS
        num_classes = 5
    else:
        labels = TWO_CLASS_LABELS
        num_classes = 2
    
    accuracy_base = random.uniform(0.65, 0.85)
    confusion_matrix = generate_confusion_matrix(num_classes, accuracy_base)
    
    error_samples = []
    sample_offset = random.randint(0, len(SAMPLE_TEXTS) // 2)
    
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and confusion_matrix[i][j] > 0:
                num_samples = min(confusion_matrix[i][j], 5)
                samples = generate_error_samples(i, j, num_samples, labels, sample_offset)
                error_samples.extend(samples)
                sample_offset += num_samples
    
    total_samples = sum(sum(row) for row in confusion_matrix)
    correct = sum(confusion_matrix[i][i] for i in range(num_classes))
    accuracy = correct / total_samples if total_samples > 0 else 0
    
    return {
        "model_name": model_name,
        "task_type": task_type,
        "labels": labels,
        "num_classes": num_classes,
        "confusion_matrix": confusion_matrix,
        "total_samples": total_samples,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 4),
        "error_samples": error_samples
    }


def get_model_category(model_name):
    for category, models in MODEL_CATEGORIES.items():
        if model_name in models:
            return category
    return 'other'


def generate_all_data():
    all_data = {
        "metadata": {
            "generated_at": "2024-01-17",
            "description": "Mock data for misclassification analysis",
            "model_categories": MODEL_CATEGORIES
        },
        "models": {},
        "categories": {
            "cnn": [],
            "rnn": [],
            "hybrid": []
        }
    }
    
    for model in ALL_MODELS:
        category = get_model_category(model)
        
        five_class_data = generate_model_data(model, 'five')
        two_class_data = generate_model_data(model, 'two')
        
        all_data["models"][model] = {
            "category": category,
            "five_class": five_class_data,
            "two_class": two_class_data
        }
        
        all_data["categories"][category].append(model)
    
    return all_data


def save_data(data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'analysis_data.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    for model_name, model_data in data["models"].items():
        model_dir = os.path.join(output_dir, 'models', model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        with open(os.path.join(model_dir, 'five_class.json'), 'w', encoding='utf-8') as f:
            json.dump(model_data["five_class"], f, ensure_ascii=False, indent=2)
        
        with open(os.path.join(model_dir, 'two_class.json'), 'w', encoding='utf-8') as f:
            json.dump(model_data["two_class"], f, ensure_ascii=False, indent=2)
    
    print(f"Data saved to {output_dir}")
    print(f"Generated data for {len(data['models'])} models")


if __name__ == '__main__':
    data = generate_all_data()
    output_dir = os.path.join(os.path.dirname(__file__), 'data')
    save_data(data, output_dir)
