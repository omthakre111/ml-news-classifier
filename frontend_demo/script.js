// console.log("Javascript is working");
// let prediction="sport";
// console.log(prediction);
// prediction="business";
// console.log(prediction);
// const result=document.getElementById("result");
// result.textContent="predicted category: Sport";

// const btn=document.getElementById("classifyBtn");
// btn.textContent="Predict Topic";

const button=document.getElementById("classifyBtn");
const result= document.getElementById("result");
const article= document.getElementById("article");

button.addEventListener("click", function(){
    const text= article.value.trim();
    if (text===""){
        result.textContent="Please enter a news article.";
        return;
    }
    else if (text.length < 20){
        result.textContent="Article too short";
    }else{
        result.textContent="Predicted category: Technology  ";

    }
    // console.log(text);
});






