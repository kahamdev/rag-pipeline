from langchain_community.document_loaders import PyPDFloader

def load_pdf(file_path:str):
     loader = PyPDFloader(file_path)
     documents = loader.load()
     return documents