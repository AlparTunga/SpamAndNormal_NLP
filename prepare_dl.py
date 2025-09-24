import pandas as pd, hashlib, re
df = pd.read_csv("TurkishSMSCollection_augmented_v2.csv", sep=';')[['Message','Group']].dropna()
df = df.drop_duplicates('Message')

def bucket(m):  # sabit hashing
    return int(hashlib.md5(m.encode()).hexdigest(),16) % 10
df['split'] = df['Message'].apply(bucket).map(lambda x:'valid' if x==9 else 'train')
df['label'] = df['Group'].map({1:1, 2:0})
df.to_csv("sms_dl_split.csv", index=False)
print(df.split.value_counts())
