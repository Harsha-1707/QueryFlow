import pandas as pd
import os
from langchain_core.documents import Document

class AQIDataLoader:
    def __init__(self, data_path=None):
        self.data_path = data_path
        
    def load_data(self):
        # Sample AQI data structure based on common Kaggle datasets
        # If no path provided, we'll create a small synthetic spatiotemporal dataset for demo
        if not self.data_path or not os.path.exists(self.data_path):
            data = {
                'City': ['Delhi', 'Delhi', 'Mumbai', 'Mumbai', 'Bangalore', 'Bangalore'],
                'Date': ['2024-01-01', '2024-01-02', '2024-01-01', '2024-01-02', '2024-01-01', '2024-01-02'],
                'AQI': [450, 480, 120, 150, 80, 75],
                'Status': ['Hazardous', 'Hazardous', 'Moderate', 'Unhealthy', 'Satisfactory', 'Satisfactory'],
                'Dominant_Pollutant': ['PM2.5', 'PM2.5', 'PM10', 'PM2.5', 'O3', 'PM2.5']
            }
            df = pd.DataFrame(data)
        else:
            df = pd.read_csv(self.data_path)
            
        return df

    def get_documents(self):
        df = self.load_data()
        docs = []
        for _, row in df.iterrows():
            content = f"On {row['Date']}, the Air Quality Index (AQI) in {row['City']} was {row['AQI']}, which is categorized as {row['Status']}. The dominant pollutant was {row['Dominant_Pollutant']}."
            metadata = {
                'source': 'Kaggle AQI Dataset',
                'city': row['City'],
                'date': row['Date'],
                'type': 'spatiotemporal'
            }
            docs.append(Document(page_content=content, metadata=metadata))
        return docs

if __name__ == "__main__":
    loader = AQIDataLoader()
    documents = loader.get_documents()
    print(f"Loaded {len(documents)} spatiotemporal documents.")
    for doc in documents[:2]:
        print(f"Content: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")
