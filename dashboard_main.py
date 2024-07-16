import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
from collections import Counter
import chardet

# Download NLTK data
nltk.download('stopwords')
nltk.download('punkt')

# Load the data
@st.cache_data
def load_data():
    # Detect file encoding
    with open('Final_data_labeled.csv', 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        encoding = result['encoding']

    # Read CSV file with detected encoding
    data = pd.read_csv('Final_data_labeled.csv', encoding=encoding)
    return data

# Preprocess text
def preprocess_text(text):
    # Convert to lowercase and tokenize
    words = word_tokenize(text.lower())
    # Remove stopwords
    stop_words = set(stopwords.words('indonesian'))
    words = [word for word in words if word not in stop_words and word.isalnum()]
    return words

# Get top n-grams
def get_top_n_gram(df, text_column, n=10, ngram_range=(1,1)):
    all_words = []
    for text in df[text_column]:
        words = preprocess_text(text)
        if ngram_range[1] > 1:
            n_grams = list(ngrams(words, ngram_range[1]))
            all_words.extend([' '.join(gram) for gram in n_grams])
        else:
            all_words.extend(words)
    return Counter(all_words).most_common(n)

# Plot n-grams
def plot_n_gram(top_n_gram, title):
    words, counts = zip(*top_n_gram)
    fig = px.bar(x=counts, y=words, orientation='h', title=title)
    fig.update_layout(xaxis_title='Count', yaxis_title='Words', height=350)
    return fig

# Create the Streamlit app
def main():
    st.set_page_config(layout="wide")
    st.title('Sentiment Analysis Dashboard for Product Reviews')

    # Load the data
    df = load_data()

    # Sidebar
    st.sidebar.header('Dashboard Controls')
    sentiment_filter = st.sidebar.multiselect('Filter by Sentiment', options=df['Sentimen'].unique(), default=df['Sentimen'].unique())

    # Filter data based on selection
    filtered_df = df[df['Sentimen'].isin(sentiment_filter)]

    # Main layout
    col1, col2, col3 = st.columns(3)

    with col1:
        # Sentiment Distribution (Bar Chart)
        st.subheader('Sentiment Distribution')
        sentiment_counts = filtered_df['Sentimen'].value_counts()
        fig = px.bar(x=sentiment_counts.index, y=sentiment_counts.values, 
                     labels={'x': 'Sentiment', 'y': 'Count'},
                     color=sentiment_counts.index)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Top 10 occurring words
        st.subheader('Top 10 Occurring Words')
        top_unigram = get_top_n_gram(filtered_df, 'Tweets', n=10, ngram_range=(1,1))
        unigram_plot = plot_n_gram(top_unigram, "Top 10 Occurring Words")
        st.plotly_chart(unigram_plot, use_container_width=True)

    with col3:
        # Top 10 occurring bigrams
        st.subheader('Top 10 Occurring Bigrams')
        top_bigram = get_top_n_gram(filtered_df, 'Tweets', n=10, ngram_range=(2,2))
        bigram_plot = plot_n_gram(top_bigram, "Top 10 Occurring Bigrams")
        st.plotly_chart(bigram_plot, use_container_width=True)

    # Word Cloud
    st.subheader('Review Word Cloud')
    text = ' '.join(filtered_df['Tweets'])
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)

    # Data Table
    st.subheader('Raw Data')
    st.dataframe(filtered_df)

if __name__ == '__main__':
    main()