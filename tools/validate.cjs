// Evaluate the actual GLSL on all 16,000 held-out feature vectors. Transform
// feedback reads float results without quantizing them to display colors.
const fs = require('node:fs');
module.exports = async function validate(page) {
  const stats = JSON.parse(fs.readFileSync('site/process/results.json'));
  const test = Buffer.concat(
    [0, 1, 2, 3].map((i) => fs.readFileSync('data/train' + i + '.bin').subarray(70000 * 14 * 4))
  );
  if (test.length !== stats.holdout * 14 * 4) throw Error('Unexpected test set size');
  const error = await page.evaluate(async (encoded) => {
    const { gl } = window.study.renderer;
    const data = new Float32Array(Uint8Array.from(atob(encoded), (s) => s.charCodeAt(0)).buffer);
    const N = data.length / 14;
    const model = await (await fetch('./network.glsl')).text();
    const program = gl.createProgram();
    function attach(type, text) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, '#version 300 es\nprecision highp float;\n' + text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    attach(
      gl.VERTEX_SHADER,
      model +
        `
        layout(location=0) in vec4 a;
        layout(location=1) in vec4 b;
        layout(location=2) in vec4 c;
        out float prediction;
        void main(){ gl_Position=vec4(0.,0.,0.,1.); prediction=dot(indirect(a,b,c), vec2(1.)); }
    `
    );
    attach(gl.FRAGMENT_SHADER, 'out vec4 color; void main(){color=vec4(0.);}');
    gl.transformFeedbackVaryings(program, ['prediction'], gl.SEPARATE_ATTRIBS);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    for (const i of [0, 1, 2]) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 56, i * 16);
    }
    const dest = gl.createBuffer();
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, dest);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, 4 * N, gl.DYNAMIC_READ);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, N);
    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);
    const output = new Float32Array(N);
    gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, output);
    if (gl.getError() !== gl.NO_ERROR) throw Error('WebGL error during inference check');
    return output.reduce((s, y, i) => s + Math.abs(y - data[i * 14 + 12] - data[i * 14 + 13]), 0) / N;
  }, test.toString('base64'));
  console.log({ samples: stats.holdout, glslMAE: error, torchMAE: stats.mae });
  if (!Number.isFinite(error) || Math.abs(error - stats.mae) > 0.00001)
    throw Error('Export does not match training');
};
