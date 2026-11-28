const form = document.querySelector("#prediction-form");
const result = document.querySelector("#result");
const errorBox = document.querySelector("#form-error");
const button = document.querySelector(".predict-button");
const subjectNames = {
  MATH: "Toán (MATH)",
  LITERATURE: "Văn (LITERATURE)",
  PHYSICS: "Lý (PHYSICS)",
  CHEMISTRY: "Hóa (CHEMISTRY)",
  BIOLOGY: "Sinh (BIOLOGY)",
  HISTORY: "Sử (HISTORY)",
  ENGLISH: "Anh (ENGLISH)",
};
let predictedScores = {};

const errorForm = document.querySelector("#error-form");
const errorChart = document.querySelector("#error-chart");
const errorSummary = document.querySelector(".error-summary");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;

  errorBox.hidden = true;
  result.hidden = true;
  document.querySelector("#error-analysis").hidden = true;
  errorChart.hidden = true;
  errorSummary.hidden = true;
  errorForm.reset();
  button.disabled = true;
  const formData = new FormData(form);
  const payload = {
    age: Number(formData.get("age")),
    grade: Number(formData.get("grade")),
    gender: formData.get("gender"),
    area: formData.get("area"),
    father_age: Number(formData.get("father_age")),
    father_job: formData.get("father_job"),
    mother_age: Number(formData.get("mother_age")),
    mother_job: formData.get("mother_job"),
    scores: Object.fromEntries(["PHYSICS", "CHEMISTRY", "BIOLOGY", "LITERATURE", "HISTORY", "ENGLISH", "MATH"].map((subject) => [subject, Number(formData.get(subject))])),
  };

  try {
    if (window.location.hostname.endsWith("github.io")) {
      throw new Error("Giao diện GitHub Pages chỉ hiển thị bản tĩnh. Hãy chạy Flask local bằng python app.py để sử dụng chức năng dự đoán.");
    }

    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || "Không thể thực hiện dự báo.");
    predictedScores = body.predictions;
    for (const [target, name] of Object.entries(subjectNames)) {
      document.querySelector(`[data-result="${target}"] .result-subject`).textContent = name;
      document.querySelector(`[data-result="${target}"] .result-value`).textContent = Number(body.predictions[target]).toFixed(2);
    }
    result.hidden = false;
    document.querySelector("#error-analysis").hidden = false;
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
  }
});

errorForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!errorForm.reportValidity()) return;

  const actualScores = new FormData(errorForm);
  const absoluteErrors = [];
  for (const [target] of Object.entries(subjectNames)) {
    const difference = predictedScores[target] - Number(actualScores.get(target));
    const absoluteError = Math.abs(difference);
    absoluteErrors.push(absoluteError);
    const accuracy = (1 - absoluteError / 10) * 100;

    const row = errorChart.querySelector(`[data-error="${target}"]`);
    const bar = row.querySelector(".error-bar");
    row.querySelector(".error-value").textContent = `${difference > 0 ? "+" : ""}${difference.toFixed(2)}`;
    row.querySelector(".error-accuracy").textContent = `${accuracy.toFixed(1)}%`;
    bar.style.width = `${absoluteError * 10}%`;
    bar.className = `error-bar ${difference > 0 ? "over" : difference < 0 ? "under" : "equal"}`;
  }

  const meanAbsoluteError = absoluteErrors.reduce((sum, value) => sum + value, 0) / absoluteErrors.length;
  document.querySelector("#mae-value").textContent = `${meanAbsoluteError.toFixed(2)} điểm`;
  document.querySelector("#accuracy-value").textContent = `${((1 - meanAbsoluteError / 10) * 100).toFixed(1)}%`;
  errorChart.hidden = false;
  errorSummary.hidden = false;
});