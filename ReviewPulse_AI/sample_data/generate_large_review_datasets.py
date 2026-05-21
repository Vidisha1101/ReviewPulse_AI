import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)
out = Path('sample_data')
out.mkdir(exist_ok=True)

positive_templates = [
    'Excellent {feature}. I am happy with the {product} and would recommend it.',
    'The {product} feels premium and the {feature} is better than expected.',
    'Great value for money. {feature} works smoothly after daily use.',
    'Loved the {feature}. Delivery was quick and setup was simple.',
    'Very satisfied with {product}. The {feature} is reliable and consistent.',
]
neutral_templates = [
    'The {product} is okay overall. {feature} is decent but not exceptional.',
    'Average experience. Some parts are good, but {issue} needs improvement.',
    'It works as expected. I have mixed feelings about the {feature}.',
    'Product is fine for casual use, although {issue} appears sometimes.',
]
negative_templates = [
    'Bad experience with {product}. Facing {issue} and support did not help.',
    'The {product} has {issue}. Very disappointed after using it for a week.',
    'Worst purchase recently. {issue} keeps happening again and again.',
    'Not worth the price because of {issue}. I may return it.',
    'Frustrated with {product}. {issue} is a recurring problem.',
]
spam_templates = [
    'FREE FREE FREE discount code visit http://example.com',
    'Best best best product buy now discount offer',
    'Promo code available whatsapp for free reward',
]

def make_file(filename, products, rows, platforms, features, issues, start_date):
    path = out / filename
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['review_text', 'rating', 'product', 'date', 'platform', 'customer_id'])
        base = datetime.strptime(start_date, '%Y-%m-%d')
        for i in range(rows):
            product = random.choice(products)
            feature = random.choice(features)
            issue = random.choice(issues)
            platform = random.choice(platforms)
            date = base + timedelta(days=random.randint(0, 210))
            roll = random.random()
            if roll < 0.52:
                rating = random.choice([4, 5, 5])
                text = random.choice(positive_templates).format(product=product, feature=feature, issue=issue)
            elif roll < 0.72:
                rating = random.choice([3, 3, 4])
                text = random.choice(neutral_templates).format(product=product, feature=feature, issue=issue)
            elif roll < 0.97:
                rating = random.choice([1, 2, 2])
                text = random.choice(negative_templates).format(product=product, feature=feature, issue=issue)
            else:
                rating = random.choice([1, 5])
                text = random.choice(spam_templates)
            writer.writerow([text, rating, product, date.strftime('%Y-%m-%d'), platform, f'CUST{i+1:05d}'])
    return path

files = [
    make_file(
        'large_mobile_reviews_600.csv',
        ['PixelMax Pro', 'NovaPhone X'],
        600,
        ['Amazon', 'Flipkart', 'Website'],
        ['camera quality', 'display', 'battery backup', 'performance', 'charging speed'],
        ['battery drain', 'heating issue', 'slow performance', 'poor delivery', 'bad customer support'],
        '2025-10-01',
    ),
    make_file(
        'large_app_reviews_800.csv',
        ['FinTrack App', 'ShopEase App', 'LearnMate App'],
        800,
        ['Google Play', 'App Store', 'Website'],
        ['login experience', 'reports', 'notifications', 'checkout flow', 'user interface'],
        ['app crash', 'slow performance', 'login bug', 'bad customer support', 'refund delay'],
        '2025-09-15',
    ),
    make_file(
        'large_audio_reviews_1000.csv',
        ['SoundBeat X2', 'BassPods Air'],
        1000,
        ['Amazon', 'Flipkart', 'E-commerce Website'],
        ['sound quality', 'bass', 'noise cancellation', 'battery backup', 'comfort'],
        ['battery drain', 'poor delivery', 'defective unit', 'bad customer support', 'charging issue'],
        '2025-08-20',
    ),
]

for file in files:
    print(file.resolve())
