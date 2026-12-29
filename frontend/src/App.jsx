import { useState } from "react";

function App() {
    const [category, setCategory] = useState("");
    const [article,setArticle]=useState("");
    const [error,setError]=useState("");


    function handleClassify() {
      const text = article.trim();
      setError("");
      setCategory("");
      if(text===""){
        setError("Please enter a news article.");
        return;
      }
      
      setCategory("sport");
    }
    function handleClear(){
      setError("");
      setArticle("");
      setCategory("");

    }

    return (
        <div>
            <h1>NewsScope</h1>

            <textarea
                rows={10}
                placeholder="Paste your news article here"
                value={article}
                onChange={(e)=>setArticle(e.target.value)}
            />
            <p>Characters: {article.length}</p>

            <br />

            <button onClick={handleClassify}>
                Classify
            </button>
            {/* <button onClick={()=> setCategory("tech")}>tech</button>
            <p>Predicted category: {category}</p> */}
            {category && <p>Predicted category: {category}</p>}
            {error && <p>{error}</p>}
            <button onClick={handleClear}>Clear</button>
        </div>
    );
}

export default App;