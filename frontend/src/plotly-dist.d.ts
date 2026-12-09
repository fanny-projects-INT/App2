// The prebuilt Plotly bundle react-plotly.js already loads (used to export figures as PNG/SVG).
declare module 'plotly.js/dist/plotly' {
  import Plotly from 'plotly.js'
  export default Plotly
}
